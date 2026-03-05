set CUDA_VISIBLE_DEVICES=0
call venv\Scripts\activate
python timm-cap-chan.py %1 --prepend_tags "your_lora_activation_tag"