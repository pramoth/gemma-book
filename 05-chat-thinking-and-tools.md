# บทที่ 5: Chat, Thinking & Tools — ร้อยทุกอย่างเข้าด้วยกัน

> **เป้าหมายของบทนี้:** เข้าใจว่าลูป "ทายคำถัดไป" ธรรมดา ๆ กลายร่างเป็นผู้ช่วยอัจฉริยะที่คุยแชต คิดวิเคราะห์ในใจ และเรียกใช้ฟังก์ชันภายนอกได้อย่างไร ทำไม `<|think|>` ถึงทำให้โมเดลฉลาดขึ้นจริง ๆ ในเชิงวิศวกรรม และดูโค้ด Python ฉบับสมบูรณ์ที่คุณเอาไปรันตรวจสอบทุกขั้นตอนได้เอง

---

## 5.1 จุดประสงค์หลัก: ทำไมโมเดลถึง "ตอบคำถาม" แทนที่จะ "ถามต่อ"?

ลองคิดดูครับ: ถ้า LLM เป็นแค่เครื่องทายคำถัดไปจากข้อมูลบนอินเทอร์เน็ต เวลาคุณพิมพ์ว่า `"สูตรเคมีของน้ำคืออะไร?"` ทำไมมันไม่ทายคำถัดไปเป็น `"ข้อ 2. สูตรเคมีของเกลือแกงคืออะไร?"` เหมือนข้อสอบบนเว็บ?

ความจริงคือ **Base Model (Pre-Trained / `-pt`) ทำแบบนั้นจริง ๆ ครับ!**

สิ่งที่เปลี่ยน Base Model ให้กลายเป็น **Instruction-Tuned Assistant (`-it`)** ที่คุยกับเราได้รู้เรื่องมี 2 อย่างทำงานคู่กัน:
1. **Post-Training** (Supervised Fine-Tuning + Reinforcement Learning) ที่สอนพฤติกรรมการเป็นผู้ช่วย
2. **Chat Template** ที่ใช้ **Special Control Tokens** จากบทที่ 1 มาขีดเส้นแบ่งบทบาทอย่างชัดเจนว่าตรงไหนคือคำสั่งระบบ ตรงไหนคือผู้ใช้ ตรงไหนคือความคิดในใจ และตรงไหนคือคำตอบ

---

## 5.2 โครงสร้างบทสนทนาของ Gemma 4 (Chat Template)

เมื่อคุณส่งข้อความแชตเข้าไป ไลบรารี (`processor.apply_chat_template(..., add_generation_prompt=True)`) จะห่อข้อความของคุณด้วย Control Tokens ไปจนถึง `<|turn>model\n` แล้วปล่อยให้ลูป Autoregressive เติมส่วนที่เหลือเองจนกว่าจะพ่น `<turn|>`:

```text
<|turn>system
<|think|>
You are a helpful science tutor.<turn|>
<|turn>user
What is the water formula?<turn|>
<|turn>model
<|channel>thought
The user is asking for the chemical formula of water (H2O).
I should state H2O clearly and explain its two hydrogen and one oxygen atoms.<channel|>
The chemical formula for water is **H₂O** (two hydrogen atoms bonded to one oxygen atom).<turn|>
```

ในมุมโปรแกรมเมอร์ นี่คือ **Protocol / Framing** ชนิดหนึ่ง (คล้าย HTTP headers หรือ XML tags) แต่แทนที่จะใช้หลายตัวอักษร มันใช้ **Atomic Token IDs** จากบทที่ 1 เช่น `<|turn>` (`105`), `<turn|>` (`106`), `<|think|>` (`98`), `<|channel>` (`100`), `<channel|>` (`101`) เพื่อให้โมเดลแยกขอบเขตได้เด็ดขาดใน 1 token ไม่มีทางสับสนกับข้อความธรรมดาของผู้ใช้

---

## 5.3 ทำไม `<|think|>` ถึงทำให้ LLM ฉลาดขึ้น? (มุมมอง Compute-per-Token)

นี่คือข้อเท็จจริงเชิงวิศวกรรมที่โปรแกรมเมอร์จะร้อง "อ๋อ" ทันที:

**ความจริงของสถาปัตยกรรม Transformer:**
ใน 1 Forward Pass (เพื่อสร้าง 1 Token) โมเดลมี **งบการคำนวณคงที่ (Fixed Compute)** — คือจำนวนเลเยอร์ที่ตายตัว (เช่น 35 เลเยอร์ใน E2B หรือ 60 เลเยอร์ใน 31B)
- ถ้าคุณถามโจทย์คณิตศาสตร์หรือบั๊กโค้ดซับซ้อน แล้วบังคับให้โมเดล **พ่นคำตอบทันทีตั้งแต่ Token แรก** มันเหมือนบังคับให้โปรแกรมคำนวณปัญหาหนัก ๆ ให้จบภายในจำนวน Loop คงที่แค่นิดเดียว โมเดลจึงต้อง **"เดา"** ออกมาใน Forward Pass เดียว!
- แต่เมื่อเปิดโหมด **`<|think|>`** โมเดลจะเปิดช่อง **`<|channel>thought ... <channel|>`** เพื่อทดเลขและเขียนลำดับความคิดออกมาทีละ Token ก่อน:
  - **ทุก Token ที่มันเขียนในช่อง `thought` จะถูกป้อนวนกลับเข้า Context Window ผ่าน Autoregressive Loop**
  - นั่นแปลว่าในก้าวถัด ๆ ไป **Self-Attention (บทที่ 3) สามารถมองย้อนกลับไปอ่านขั้นตอนที่ตัวเองเพิ่งทดไว้ ตรวจสอบสมมติฐาน จับผิดตัวเอง และแก้ทางได้** ก่อนจะปิด `<channel|>` แล้วเขียนคำตอบสุดท้ายให้ผู้ใช้!

พูดง่าย ๆ ในภาษาโปรแกรมเมอร์: **`<|think|>` คือการเปลี่ยนเวลาที่ยอมรอ (Inference-time Compute) ให้กลายเป็น "RAM กระดาษทด (Scratchpad)" เพื่อขยายความลึกในการคิดของโมเดลแบบไดนามิก!**

> **ทริคประหยัด Context ในแชตหลายรอบ (Multi-turn Thought Stripping):**
> เมื่อคุยกันหลายเทิร์น Gemma 4 จะ **ตัดบล็อก `<|channel>thought ... <channel|>` ของเทิร์นเก่า ๆ ทิ้ง** ก่อนส่งเทิร์นใหม่เข้าไป (ยกเว้นกรณีที่ยังอยู่ระหว่างการเรียก Tool หลายขั้นภายในเทิร์นเดียวกัน) เพื่อให้ Context สะอาด ประหยัด token และตอบเร็วขึ้น ซึ่ง `processor.parse_response()` ใน Hugging Face จัดการให้โดยอัตโนมัติ

---

## 5.4 Tool Calling: ให้โมเดล "เรียกใช้ฟังก์ชัน" ในโค้ดเรา

กลไกเดียวกันนี้ขยายไปสู่ **Tool Calling** ได้อย่างเรียบง่าย:
1. คุณประกาศสเปกฟังก์ชันที่ให้โมเดลเรียกใช้ได้ไว้ในบล็อก `<|tool> ... <tool|>`
2. เมื่อโมเดลตัดสินใจว่าต้องเรียกฟังก์ชัน (เช่น ดึงข้อมูลอากาศ หรือคิวรีฐานข้อมูล) มันจะพ่นข้อความโครงสร้าง **`<|tool_call> ... <tool_call|>`** (ใช้ `<|"|>` คั่น String เพื่อกันปัญหา escape quotes) แล้ว **หยุดรอที่ Stop Token `<|tool_response>`**
3. โค้ดฝั่งแอปพลิเคชันของคุณรับช่วงต่อ → รันฟังก์ชันจริง → เอาผลลัพธ์ใส่ต่อท้ายในบล็อก `<|tool_response> ... <tool_response|>` แล้วส่งกลับเข้า Pipeline ให้ Gemma 4 อ่านผลลัพธ์และสรุปตอบผู้ใช้

---

## 5.5 ลองรันดูทุกขั้นตอนด้วยตัวเองใน Python

โค้ดด้านล่างนี้ใช้ Hugging Face `transformers` เพื่อส่องดูทุกด่านที่เราเรียนมาตั้งแต่บทที่ 1 ถึงบทที่ 5 บน **`google/gemma-4-E2B-it`** ได้จริงในไม่กี่บรรทัด:

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, TextStreamer

MODEL_ID = "google/gemma-4-E2B-it"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID, dtype="auto", device_map="auto"
)
streamer = TextStreamer(processor)

# 1. สร้าง Chat Prompt พร้อมเปิดโหมดคิดวิเคราะห์ <|think|>
messages = [
    {"role": "user", "content": "Why does ice float on liquid water?"}
]
raw_prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)
print("=== Raw Prompt with Gemma 4 Control Tokens ===")
print(raw_prompt)

# 2. ด่าน 1: Tokenization (แปลงเป็น Token IDs จากพจนานุกรม 262,144 ช่อง)
inputs = processor(text=raw_prompt, return_tensors="pt").to(model.device)
input_ids = inputs["input_ids"][0]
print(f"\n=== Tokenized into {len(input_ids)} Token IDs ===")
for tid in input_ids[:12]:
    print(f"ID {int(tid):>6} -> {repr(processor.decode([tid]))}")

# 3. ด่าน 2-5: รัน Autoregressive Loop ด้วยค่า Sampling มาตรฐานของ Gemma 4
outputs = model.generate(
    **inputs,
    streamer=streamer,
    max_new_tokens=1024,
    do_sample=True,
    temperature=1.0,
    top_k=64,
    top_p=0.95,
)

# 4. ถอดรหัสและแยกช่องความคิด (<|channel>thought...<channel|>) ออกจากคำตอบจริง
generated_text = processor.decode(
    outputs[0][len(input_ids):], skip_special_tokens=False
)
parsed = processor.parse_response(generated_text, prefix="")

print("\n=== Internal Reasoning (Thought Channel) ===")
print(parsed.get("thinking", "(Thinking disabled)"))

print("\n=== Final Answer ===")
print(parsed["content"])
```

---

## บทสรุปรวมทั้งเล่ม: 5 ด่านที่ทำงานประสานกันในเสี้ยววินาที

ทุกครั้งที่คุณกดส่งข้อความหา Gemma 4 ทั้ง 5 ด่านนี้จะทำงานประสานกันเหมือนสายพานโรงงานความเร็วสูง:

1. **Tokenization:** หั่นข้อความ โค้ด ตัวเลข และ Control Tokens เป็นรหัส `Token ID` จากตาราง **`262,144` ช่อง** (Hot Path เก็บคำ/ตัวอักษรบ่อย + Cold Path ใช้เลโก้ 256 UTF-8 bytes ทำให้ไม่มีวันเสียข้อมูลเป็น `<unk>`)
2. **Embeddings:** เปิดตารางแบบ `O(1)` แปลง ID (รวมถึงภาพและเสียงที่เป็น Soft Tokens) ให้เป็น Vector ความหมายขนาด `1,536–5,376` มิติ และเสริมความรู้แบบไม่เปลือง VRAM บนมือถือ (E2B/E4B) ด้วย **Per-Layer Embeddings (PLE)**
3. **Attention & Transformer Layers:** เชื่อมบริบทได้ยาวถึง **128K–256K tokens** ด้วยการสลับ **Local Sliding Window** กับ **Global Attention** (`p-RoPE` + บีบ KV Cache ด้วย `K=V` หรือ Cross-Layer KV Sharing) คู่กับ **GeGLU FFN** หรือ **Mixture-of-Experts (MoE)**
4. **Next-Token Sampling:** แปลง Vector สุดท้ายเป็น `262,144` logits → Softcapping (`30.0`) → Softmax (`T = 1.0`) → กรองด้วย `Top-K (64)` และ `Top-P (0.95)` → สุ่มเลือกคำถัดไป (เร่งสปีดได้ด้วย **MTP Speculative Decoding** หรือ **DiffusionGemma**)
5. **Chat Templates, Thinking & Tools:** ใช้ Control Tokens (`<|turn>`, `<|think|>`, `<|channel>thought`, `<|tool_call>`) เปลี่ยนลูปทายคำถัดไปให้มีกระดาษทดความคิด ตรวจสอบตัวเองได้ และเชื่อมต่อกับโลกภายนอกได้จริง

---

[← บทที่ 4: Sampling & Decoding](./04-sampling-and-decoding.md) | [กลับหน้าสารบัญ](./README.md)
