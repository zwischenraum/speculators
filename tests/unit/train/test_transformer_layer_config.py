from transformers import PretrainedConfig

from scripts import train


class Lfm2StyleConfig(PretrainedConfig):
    model_type = "lfm2_test"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = 65536
        self.hidden_size = 1024
        self.intermediate_size = 6656
        self.num_hidden_layers = 16
        self.num_attention_heads = 16
        self.num_key_value_heads = 8
        self.max_position_embeddings = 128000
        self.initializer_range = 0.02
        self.norm_eps = 1e-5
        self.rope_parameters = {"rope_theta": 1000000.0, "rope_type": "default"}


def test_create_transformer_layer_config_accepts_norm_eps(monkeypatch):
    monkeypatch.setattr(
        train.AutoConfig,
        "from_pretrained",
        lambda _name_or_path: Lfm2StyleConfig(),
    )

    config = train.create_transformer_layer_config(
        verifier_name_or_path="LiquidAI/LFM2-350M",
        num_layers=3,
        draft_arch="llama",
        hidden_act="silu",
        sliding_window=2048,
        sliding_window_indices=[],
    )

    assert config.hidden_size == 1024
    assert config.rms_norm_eps == 1e-5
    assert config.num_hidden_layers == 3
    assert config.rope_parameters["rope_theta"] == 1000000.0
