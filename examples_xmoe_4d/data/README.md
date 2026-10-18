### Creating the sample dataset

`prepare_data_ae.sh` downloads a 1 GB sample of OSCAR and the GPT-2 vocabulary and
writes `my-gpt2_text_document.bin` and `.idx`, the files the training templates
read (`DATA_PATH=../data/my-gpt2_text_document`):

```bash
bash prepare_data_ae.sh
```

The script installs `regex` and `nltk` with pip, then runs these steps:

```bash
wget https://huggingface.co/bigscience/misc-test-data/resolve/main/stas/oscar-1GB.jsonl.xz
xz -d oscar-1GB.jsonl.xz
wget https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-vocab.json
wget https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-merges.txt
python ../../tools/preprocess_data.py \
    --input oscar-1GB.jsonl \
    --output-prefix my-gpt2 \
    --vocab-file gpt2-vocab.json \
    --dataset-impl mmap \
    --tokenizer-type GPT2BPETokenizer \
    --merge-file gpt2-merges.txt \
    --workers 4
```
