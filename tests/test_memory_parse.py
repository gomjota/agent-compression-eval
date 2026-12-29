import unittest

from agent_compression_eval.server import parse_llama_memory

SAMPLE_LOG = """
0.00.264.665 I common_memory_breakdown_print: | memory breakdown [MiB]  | total    free     self   model   context   compute    unaccounted |
0.00.264.669 I common_memory_breakdown_print: |   - Host                |                   1103 =   883 +       0 +     220                |
0.00.264.669 I common_memory_breakdown_print: |   - MTL0 (Apple M4 Pro) | 38338 = 21312 + (17025 = 16332 +     536 +     156) +      -17024 |
0.00.264.670 I load_tensors: MTL0_Mapped model buffer size = 15862.99 MiB
0.00.264.671 I llama_kv_cache: size =  136.00 MiB (  8192 cells,   8 layers,  4/1 seqs), K (q8_0):   68.00 MiB, V (q8_0):   68.00 MiB
0.00.264.672 I llama_kv_cache: size =  382.50 MiB (  4608 cells,  40 layers,  4/1 seqs), K (q8_0):  191.25 MiB, V (q8_0):  191.25 MiB
0.00.264.673 I llama_memory_recurrent: size =   14.62 MiB (     4 cells,  48 layers, 4 seqs  0 rs_seq), R (f32):   14.62 MiB, S (f32):    0.00 MiB, P (f32):    0.00 MiB
0.28.086.893 I common_memory_breakdown_print: | memory breakdown [MiB]  | total    free     self   model   context   compute    unaccounted |
0.28.086.896 I common_memory_breakdown_print: |   - Host                |                    993 =   883 +       0 +     110                |
0.28.086.896 I common_memory_breakdown_print: |   - MTL0 (Apple M4 Pro) | 38338 = 21312 + (17025 = 16332 +     536 +     156) +           0 |
"""


class MemoryParseTests(unittest.TestCase):
    def test_parse_breakdown_and_kv_lines(self):
        memory = parse_llama_memory(SAMPLE_LOG)
        self.assertEqual(memory["model_mib"], 16332)
        self.assertEqual(memory["context_mib"], 536)
        self.assertEqual(memory["compute_mib"], 156)
        self.assertEqual(memory["kv_cache_mib"], 518.5)
        self.assertEqual(memory["recurrent_state_mib"], 14.62)
        self.assertEqual(memory["total_state_mib"], 533.12)
        self.assertEqual(len(memory["kv_components"]), 3)
        self.assertEqual(memory["device_rows"]["MTL0"]["model_mib"], 16332)

    def test_empty_log(self):
        memory = parse_llama_memory("")
        self.assertIsNone(memory["model_mib"])
        self.assertEqual(memory["kv_cache_mib"], 0.0)
        self.assertEqual(memory["total_state_mib"], 0.0)


if __name__ == "__main__":
    unittest.main()
