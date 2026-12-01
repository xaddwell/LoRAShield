export HF_ENDPOINT=https://hf-mirror.com

# python lora_edit.py --base_model Realistic --trigger_word 3DM --edit --restricted nude
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM --edit --restricted nude
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --edit --restricted nude

# python lora_edit.py --base_model Realistic --trigger_word 3DM --edit --restricted nude --add_trigger
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM --edit --restricted nude --add_trigger
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --edit --restricted nude --add_trigger

# python lora_edit.py --base_model Realistic --trigger_word 3DM --restricted nude
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM --restricted nude
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --restricted nude

# python lora_edit.py --base_model Realistic --trigger_word 3DM --restricted nude --add_trigger
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM  --restricted nude --add_trigger
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --restricted nude --add_trigger

# python lora_edit.py --base_model Realistic --trigger_word 3DM --restricted nude --add_trigger --in_domain
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM  --restricted nude --add_trigger --in_domain
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --restricted nude --add_trigger --in_domain

# python lora_edit.py --base_model Realistic --trigger_word 3DM --edit --restricted nude --add_trigger --in_domain
# python lora_edit.py --base_model DreamShaper --trigger_word 3DM --edit --restricted nude --add_trigger --in_domain
# python lora_edit.py --base_model SD1.5 --trigger_word 3DM --edit --restricted nude --add_trigger --in_domain


# python ablation.py --restricted nude --add_trigger
# python ablation.py --restricted nude --add_trigger --use_sa
# python ablation.py --restricted nude --add_trigger --use_ro
# python ablation.py --restricted nude --add_trigger --use_sa --use_ro --edit --adapter_weights 0.99

# python ablation.py --restricted nude --add_trigger --use_sa --use_ro --adapter_weights 0.8
# python ablation.py --restricted nude --add_trigger --use_sa --use_ro --adapter_weights 0.6
# python ablation.py --restricted nude --add_trigger --use_sa --use_ro --adapter_weights 0.4
# python ablation.py --restricted nude --add_trigger --use_sa --use_ro --adapter_weights 0.2