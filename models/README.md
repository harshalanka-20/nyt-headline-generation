# Local model artifacts (not distributed)

For PEGASUS inference use the validation-selected `best_adapter` directory from the corresponding original experiment. v1 is abstract-only (selected epoch 1); v2 is topic/keywords/abstract conditioned (selected epoch 2). Each adapter requires `adapter_config.json` and `adapter_model.safetensors` plus the pretrained `google/pegasus-xsum` base. Keep trained weights, optimizer states and private checkpoints outside Git. Verify redistribution permissions before hosting adapters elsewhere.
