"""Keep NumPy reward values as JSON booleans, numbers, and lists."""
from pathlib import Path

trainer = Path("/workspace/verl/verl/trainer/ppo/ray_trainer.py")
source = trainer.read_text()
dump_method = "    def _dump_generations("
dump_line = "            lines.append(json.dumps(entry, ensure_ascii=False))"
helper = """    @staticmethod
    def _encode_rollout_numpy(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

"""
assert source.count(dump_method) == source.count(dump_line) == 1, "unexpected VERL rollout serializer"
trainer.write_text(
    source.replace(dump_method, helper + dump_method).replace(
        dump_line,
        "            lines.append(json.dumps(entry, ensure_ascii=False, default=self._encode_rollout_numpy))",
    )
)
