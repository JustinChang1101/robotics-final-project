# Robotics final project

## Voice command to item-and-amount JSON

`voice_to_vla_json.py` records one short command from the default microphone,
transcribes it with the OpenAI API, then extracts the requested item and amount.
There is no fixed list of materials or amount expressions. This program does not
emit robot actions: the downstream VLA/controller must check whether the item is
available and map the requested amount to a material-specific target.

If you want to test on windows:
```bash
# install pixi environment (voice-test)
pixi install -e voice-test

# enter pixi
pixi shell -e voice-test

# enter API key
$env:OPENAI_API_KEY="你的 API KEY"

# test with text
python voice_to_vla_json.py `
    --text "幫我拿半杯紅豆" `
    --output command.json

# test with speech
python voice_to_vla_json.py `
    --seconds 5 `
    --output command.json`
    --list-device ` # find your microphone ID
    --device <your_id>
```
   For example, say: `MIRA，幫我拿半杯紅豆。`


For `MIRA，幫我拿半杯紅豆。`, the output is equivalent to:

```json
{
  "schema_version": "2.1",
  "source": "voice",
  "transcript": "幫我拿8分滿的紅豆",
  "status": "extracted",
  "item": "紅豆",
  "amount": "八分滿",
  "amount_ratio": 0.8,
  "clarification": ""
}
```

When either field is unclear, `status` is `needs_clarification` and the JSON
contains a short Chinese follow-up question instead.

## When test on MIRA:

change the environment from `-e voice-test` to `-e default`