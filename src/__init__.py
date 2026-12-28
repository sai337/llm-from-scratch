# src package marker.
#
# Note: the step files are named 01_tokenizer.py, 02_embeddings.py, ...
# Python cannot `import` a module whose name starts with a digit, so the
# steps load each other by file path (see the small importlib lines
# at the top of 06_block.py, 07_model.py, 08_train.py, 09_generate.py and
# 10_finetune.py) instead of with normal imports. That is the only reason
# for them — the teaching code itself stays plain.
