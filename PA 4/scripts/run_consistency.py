from common.utils import load_config
from task3_speculative.sampler.validate import consistency
cfg = load_config("task3"); consistency(cfg, n_prompts=24, n_samples=20, n_tokens=32)
