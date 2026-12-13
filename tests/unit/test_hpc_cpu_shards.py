import json
from pathlib import Path
import pytest
import sentencepiece as spm
from services.training.cpu_pipeline import inspect_inputs,prepare_text
from services.training.cpu_shards import prepare_shards,verify_dataset,SPECIAL
from services.training.local_database import open_local_database
from training.hpc.distributed_dataset import DistributedTokenDataset


def setup(tmp_path):
    p=tmp_path/"text.txt"
    p.write_text("hello world hello world "*30)
    prefix=tmp_path/"model"
    spm.SentencePieceTrainer.train(input=str(p),model_prefix=str(prefix),model_type="bpe",
        vocab_size=32,hard_vocab_limit=False,pad_id=0,unk_id=1,bos_id=2,eos_id=3,
        pad_piece='<pad>',unk_piece='<unk>',bos_piece='<bos>',eos_piece='<eos>',
        user_defined_symbols=list(SPECIAL[4:]),num_threads=1)
    _,_,ledger,catalog=open_local_database(tmp_path/"db")
    corpus=prepare_text(inspect_inputs([p]),tmp_path/"corpus",ledger,catalog,"a"*40)
    return corpus,prefix.with_suffix(".model"),ledger,catalog


def test_shards_reuse_and_distributed_reader(tmp_path):
    corpus,model,l,c=setup(tmp_path)
    args=(corpus["sha256"],model,tmp_path/"shards",l,c,"b"*40)
    result=prepare_shards(*args,shard_tokens=16)
    manifest=verify_dataset(result["locator"])
    assert manifest["total_tokens"]>16
    assert prepare_shards(*args,shard_tokens=16)==result
    ds=DistributedTokenDataset(Path(result["locator"]).parent,4,1,1,0,32000)
    assert ds.batch(0)[0].shape==(1,4)
    p=Path(result["locator"]).parent/manifest["shards"][0]["name"]
    with p.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="integrity"):
        verify_dataset(result["locator"])


def test_incompatible_vocab(tmp_path):
    corpus,model,l,c=setup(tmp_path)
    with pytest.raises(ValueError,match="vocabulary"):
        prepare_shards(corpus["sha256"],model,tmp_path/"shards",l,c,"b"*40,model_vocab_size=11)
