
"""Custom BPE tokenizer for Ved.Ai V2."""

from pathlib import Path
from tokenizers import Tokenizer


class CustomBPETokenizer:

    def __init__(self, tokenizer_path=None):

        if tokenizer_path is None:
            tokenizer_path = (
                Path(__file__).resolve().parent
                / "artifacts"
                / "bpe_8000"
                / "tokenizer.json"
            )

        self._tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        self.pad_token_id = self._tokenizer.token_to_id("<pad>")
        self.unk_token_id = self._tokenizer.token_to_id("<unk>")
        self.bos_token_id = self._tokenizer.token_to_id("<bos>")
        self.eos_token_id = self._tokenizer.token_to_id("<eos>")

        assert [
            self.pad_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id
        ] == [0, 1, 2, 3]

    @property
    def vocab_size(self):
        return self._tokenizer.get_vocab_size()

    def encode(self, text, add_bos=False, add_eos=False):

        ids = self._tokenizer.encode(
            text,
            add_special_tokens=False
        ).ids

        if add_bos:
            ids = [self.bos_token_id] + ids

        if add_eos:
            ids = ids + [self.eos_token_id]

        return ids

    def decode(self, token_ids, skip_special_tokens=True):

        return self._tokenizer.decode(
            list(token_ids),
            skip_special_tokens=skip_special_tokens
        )

    def encode_batch(self, texts, add_bos=False, add_eos=False):

        return [
            self.encode(text, add_bos, add_eos)
            for text in texts
        ]

    def decode_batch(self, sequences, skip_special_tokens=True):

        return [
            self.decode(ids, skip_special_tokens)
            for ids in sequences
        ]
