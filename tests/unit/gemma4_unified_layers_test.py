# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Gemma 4 Unified layers comparing MaxText against PyTorch reference."""

import os
import sys
import unittest
import numpy as np
import pytest

# Add transformers-reference to sys.path if present
TRANSFORMERS_REF_PATH = "/usr/local/google/home/iharsh/all-repos/transformers-reference/src"
if os.path.exists(TRANSFORMERS_REF_PATH) and TRANSFORMERS_REF_PATH not in sys.path:
  sys.path.insert(0, TRANSFORMERS_REF_PATH)

try:
  import torch
  from transformers.models.gemma4_unified.configuration_gemma4_unified import (
      Gemma4UnifiedVisionConfig,
      Gemma4UnifiedTextConfig,
  )
  from transformers.models.gemma4_unified.modeling_gemma4_unified import (
      Gemma4UnifiedVisionEmbedder as TorchGemma4UnifiedVisionEmbedder,
      Gemma4UnifiedMultimodalEmbedder as TorchGemma4UnifiedMultimodalEmbedder,
      Gemma4UnifiedRMSNorm as TorchGemma4UnifiedRMSNorm,
  )
  from tests.utils.multimodal_test_utils import (
      assert_all_close_jax_torch,
      create_random_jax_torch,
  )

  HAS_TORCH = True
except ImportError:
  HAS_TORCH = False

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.common import common_types
from maxtext.utils.globals import MAXTEXT_REPO_ROOT
from maxtext.models.gemma4_vision import (
    Gemma4UnifiedVisionEmbedder as JaxGemma4UnifiedVisionEmbedder,
    Gemma4VisionProjector as JaxGemma4VisionProjector,
    patchify,
)


def create_random_jax_torch(*shape):
  """Creates matching random tensors in JAX and PyTorch."""
  np_data = np.random.randn(*shape).astype(np.float32)
  return jnp.array(np_data), torch.from_numpy(np_data)


def assert_all_close_jax_torch(jax_out, torch_out, atol=1e-3, rtol=1e-3, error_msg=""):
  """Asserts that JAX and PyTorch outputs match within tolerance."""
  jax_np = np.array(jax_out)
  torch_np = torch_out.detach().cpu().numpy()
  np.testing.assert_allclose(jax_np, torch_np, atol=atol, rtol=rtol, err_msg=error_msg)


def copy_unified_vision_embedder_weights(torch_model, jax_model):
  """Copies weights from PyTorch Gemma4UnifiedVisionEmbedder to JAX."""
  # patch_ln1
  jax_model.patch_ln1.scale.value = jnp.array(torch_model.patch_ln1.weight.detach().cpu().numpy())
  jax_model.patch_ln1.bias.value = jnp.array(torch_model.patch_ln1.bias.detach().cpu().numpy())

  # patch_dense
  jax_model.patch_dense.kernel.value = jnp.array(torch_model.patch_dense.weight.detach().cpu().numpy().T)
  jax_model.patch_dense.bias.value = jnp.array(torch_model.patch_dense.bias.detach().cpu().numpy())

  # patch_ln2
  jax_model.patch_ln2.scale.value = jnp.array(torch_model.patch_ln2.weight.detach().cpu().numpy())
  jax_model.patch_ln2.bias.value = jnp.array(torch_model.patch_ln2.bias.detach().cpu().numpy())

  # pos_embedding: torch shape (pos_size, 2, embed_dim) -> jax shape (pos_size, 2, embed_dim)
  jax_model.pos_embedding.value = jnp.array(torch_model.pos_embedding.detach().cpu().numpy())

  # pos_norm
  jax_model.pos_norm.scale.value = jnp.array(torch_model.pos_norm.weight.detach().cpu().numpy())
  jax_model.pos_norm.bias.value = jnp.array(torch_model.pos_norm.bias.detach().cpu().numpy())


class TestGemma4UnifiedVisionEmbedder(unittest.TestCase):
  """Test cases for Gemma4UnifiedVisionEmbedder comparing JAX and PyTorch."""

  def setUp(self):
    base_config_path = os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")
    self.config = pyconfig.initialize(
        ["", base_config_path],
        model_name="gemma4-12b",
        use_multimodal=True,
        attention="dot_product",
        matmul_precision="highest",
        dropout_rate=0.0,
        dtype="float32",
        dtype_mm="float32",
        weight_dtype="float32",
    )
    devices = np.array(jax.devices()).reshape(1, 1, 1, -1)
    self.mesh = Mesh(devices, ("data", "fsdp", "fsdp_transpose", "tensor"))

  @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch or transformers reference not available")
  def test_unified_vision_embedder_matches_torch(self):
    torch_vis_cfg = Gemma4UnifiedVisionConfig(
        patch_size=16,
        pooling_kernel_size=3,
        mm_embed_dim=self.config.hidden_size_for_vit,
        mm_posemb_size=self.config.num_position_embeddings_for_vit,
        output_proj_dims=self.config.base_emb_dim,
    )
    torch_text_cfg = Gemma4UnifiedTextConfig(
        hidden_size=self.config.base_emb_dim,
    )

    torch_embedder = TorchGemma4UnifiedVisionEmbedder(torch_vis_cfg, torch_text_cfg)
    torch_embedder.eval()

    jax_embedder = JaxGemma4UnifiedVisionEmbedder(self.config, self.mesh, rngs=nnx.Rngs(42))
    copy_unified_vision_embedder_weights(torch_embedder, jax_embedder)

    batch_size = 2
    h, w, c = 672, 960, 3
    patch_size = 16
    pooling_kernel_size = 3
    model_patch_size = patch_size * pooling_kernel_size  # 48

    # Create random images in NHWC format
    jax_images, _ = create_random_jax_torch(batch_size, h, w, c)

    # Patchify into merged 48x48 patches
    jax_patches, jax_positions = patchify(jax_images, model_patch_size)
    torch_patches = torch.from_numpy(np.array(jax_patches))
    torch_positions = torch.from_numpy(np.array(jax_positions)).long()

    # Step 1: Forward through patch embedder + positional embedding + pos_norm
    # In PyTorch: LN1 -> Dense -> LN2 -> +pos_embs -> pos_norm
    with torch.no_grad():
      target_dtype = torch_embedder.patch_dense.weight.dtype
      pt_hidden = torch_embedder.patch_ln1(torch_patches.to(target_dtype))
      pt_hidden = torch_embedder.patch_dense(pt_hidden)
      pt_hidden = torch_embedder.patch_ln2(pt_hidden)

      clamped = torch_positions.clamp(min=0).long()
      valid = (torch_positions != -1).to(torch_embedder.pos_embedding.dtype).unsqueeze(-1)
      axes = torch.arange(2, device=torch_positions.device)
      pos_embs = (torch_embedder.pos_embedding[clamped, axes] * valid).sum(-2)
      pt_hidden = pt_hidden + pos_embs
      pt_hidden = torch_embedder.pos_norm(pt_hidden)

    # In JAX: JaxGemma4UnifiedVisionEmbedder
    jax_output = jax_embedder(jax_images, deterministic=True).squeeze(1)

    assert_all_close_jax_torch(
        jax_output,
        pt_hidden,
        rtol=1e-3,
        atol=1e-3,
        error_msg="Gemma4UnifiedVisionEmbedder outputs differ between JAX and PyTorch",
    )

    # Step 2: Test Multimodal Projector (RMSNorm without scale -> Dense)
    jax_projector = JaxGemma4VisionProjector(self.config, self.mesh, rngs=nnx.Rngs(42))
    # Copy projector weights from torch multimodal_embedder
    jax_projector.projection.kernel.value = jnp.array(
        torch_embedder.multimodal_embedder.embedding_projection.weight.detach().cpu().numpy().T
    )

    with torch.no_grad():
      pt_projected = torch_embedder.multimodal_embedder(pt_hidden)
    jax_projected = jax_projector(jax_output)

    assert_all_close_jax_torch(
        jax_projected,
        pt_projected,
        rtol=1e-3,
        atol=1e-3,
        error_msg="Gemma4VisionProjector outputs differ between JAX and PyTorch",
    )


if __name__ == "__main__":
  unittest.main()
