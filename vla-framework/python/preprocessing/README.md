# Lerobot dataset

## Modify Task
```bash
pixi run lerobot-edit-dataset \
    --repo_id dididog/piper_screw_driver_green \
    --root ~/lerobot_datasets/piper_screw_driver_green \
    --operation.type modify_tasks \
    --operation.new_task "Pick up the green-handled screwdriver and put it into a holder" \
    --push_to_hub true
```

```bash
lerobot-edit-dataset \
    --repo_id dididog/piper_pick_up_bottle \
    --operation.type modify_tasks \
    --operation.episode_tasks '{"0": "Task A", "1": "Task B", "2": "Task A"}' \
    --push_to_hub true
```

## Split dataset
```bash
lerobot-edit-dataset \
    --repo_id dididog/piper_pick_up_bottle \
    --operation.type split \
    --operation.splits '{"task1": [1,4,8,13,16,18,21,22,25,33,34,37,38,46,49,66,68,69,71,76,81,82,83,85,86,88,90,101,105,118], "task2": [3,11,12,14,17,20,28,29,30,39,41,43,50,51,56,58,60,63,65,67,70,74,96,97,102,104,106,109,114,119], "task3": [6,7,9,10,15,24,32,42,44,47,48,52,53,59,61,62,72,73,75,84,87,92,98,99,100,108,110,113,115,117], "task4": [0,2,5,19,23,26,27,31,35,36,40,45,54,55,57,64,77,78,79,80,89,91,93,94,95,103,107,111,112,116]}' \
    --push_to_hub true
```

# Merge dataset
```bash
lerobot-edit-dataset \
    --repo_id dididog/piper_pick_up_bottle \
    --new_repo_id dididog/piper_pick_up_bottle \
    --operation.type merge \
    --operation.repo_ids "['dididog/piper_pick_up_bottle_task1', 'dididog/piper_pick_up_bottle_task2', dididog/piper_pick_up_bottle_task3, dididog/piper_pick_up_bottle_task4]" \
    --push_to_hub true
```

reference: https://huggingface.co/docs/lerobot/main/en/using_dataset_tools#modify-tasks