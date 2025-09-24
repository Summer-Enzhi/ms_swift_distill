curl http://11.222.193.232:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-d '{
"model": "Qwen2.5-Omni-7B",
"messages": [{"role": "user", "content": [
    {"type": "audio", "audio": "http://9.223.97.217/dat_zh_open/wenetspeech/data/test_meeting/third_party/B00032/TEST_MEETING_T0000008369.opus"}
]}],
"max_tokens": 256,
"temperature": 0
}'