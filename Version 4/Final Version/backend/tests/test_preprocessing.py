import unittest

from app.preprocessing import chunk_text


class PolicyPreprocessingTests(unittest.TestCase):
    def test_chunks_long_text_with_overlap(self):
        text = "one two three four five six seven eight nine ten"
        chunks = chunk_text(text, chunk_size=20, overlap=5)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 20 for chunk in chunks))
        self.assertTrue(any(
            left.split()[-1] == right.split()[0]
            for left, right in zip(chunks, chunks[1:])
        ))

    def test_empty_text_produces_no_chunks(self):
        self.assertEqual(chunk_text(" \n\t "), [])

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
