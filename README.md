# เจาะลึกการทำงานของ LLM ฉบับโปรแกรมเมอร์ (ด้วย Gemma 4)

> เรียบเรียงใหม่จาก [How LLMs work (with Gemma 4)](https://gemma.ai/learn/how-llms-work/) ให้เป็นหนังสือ Markdown อ่านลื่นแบบรวดเดียวจบ (ไม่ต้องกด interactive) โดยอธิบายด้วย **มุมมองของโปรแกรมเมอร์ (First Principles)** เน้นเข้าใจ *"ทำไมต้องออกแบบแบบนี้"* มากกว่าท่องสูตร พร้อมแทรกช่วง **Q&A เจาะลึก** ที่คุยกันระหว่างอ่าน

---

## หนังสือเล่มนี้อ่านอย่างไร?

หัวใจของ Large Language Model (LLM) อย่าง **Gemma 4** จริง ๆ แล้วเรียบง่ายกว่าที่คิดมาก:
**มันคือฟังก์ชันที่รับลำดับของข้อมูลเข้าไป (ข้อความ, โค้ด, รูปภาพ หรือเสียง) แล้วคำนวณความน่าจะเป็นของ "ชิ้นส่วนคำถัดไป" จากพจนานุกรมขนาด `262,144` ช่อง จากนั้นเลือกมา 1 ชิ้น แล้ววนลูปทำซ้ำไปเรื่อย ๆ**

ความมหัศจรรย์คือ จากลูปง่าย ๆ แค่นี้เองที่ทำให้มันเขียนโค้ด แก้โจทย์คณิตศาสตร์ แปลได้กว่า 140 ภาษา และคิดเป็นขั้นตอนได้

เพื่อให้เข้าใจโดยไม่ต้องกลัวคณิตศาสตร์ หนังสือเล่มนี้จะพาคุณเดินตามข้อมูล 1 Prompt ตั้งแต่ต้นจนจบ **5 ด่าน (5-Stage Pipeline)** ด้วยภาษาและโครงสร้างข้อมูลที่โปรแกรมเมอร์คุ้นเคย เช่น Array, Lookup Table, Cache, Memory Alignment และ Trade-off ของ RAM vs. Compute

---

## ภาพรวม 5 ด่านของ LLM Pipeline

ทุกครั้งที่คุณส่ง Prompt เข้าไปหา Gemma 4 ข้อมูลจะไหลผ่าน 5 ด่านนี้เพื่อสร้างคำตอบออกมา **ทีละ 1 Token** แล้วส่ง Token ใหม่นั้นวนกลับไปที่ด่านที่ 2 ซ้ำไปเรื่อย ๆ จนกว่าจะเจอสัญญาณหยุด (`<turn|>`)

```mermaid
flowchart LR
    A["<b>1. Tokenization</b><br/>Text → Token IDs<br/>(262,144 vocab)"] --> B["<b>2. Embeddings</b><br/>IDs → Meaning Vectors<br/>(+ PLE บน E2B/E4B)"]
    B --> C["<b>3. Transformer Layers</b><br/>Local / Global Attention<br/>+ GeGLU FFN หรือ MoE"]
    C --> D["<b>4. Next-Token Sampling</b><br/>Logits → Softmax →<br/>Temp / Top-K / Top-P"]
    D --> E["<b>5. Autoregressive Loop</b><br/>ต่อท้าย Token ID แล้ววนซ้ำ"]
    E -. "รอบถัดไป" .-> B
```

ถ้าเขียนเป็น Pseudocode แบบโปรแกรมเมอร์ ภาพรวมทั้งหมดจะหน้าตาแบบนี้:

```python
token_ids = tokenize(prompt)                      # ด่าน 1: String -> list[int]

while True:
    vectors = embed(token_ids)                    # ด่าน 2: int -> vector ความหมาย
    hidden  = transformer_layers(vectors)         # ด่าน 3: เชื่อมบริบท + คิดลึก
    next_id = sample_next_token(hidden[-1])       # ด่าน 4: ทาย Token ถัดไป 1 ตัว

    if next_id in (TURN_END_ID, EOS_ID):          # ด่าน 5: เจอสัญญาณหยุดหรือยัง?
        break
    token_ids.append(next_id)                     # ต่อท้ายแล้ววนลูปใหม่!
```

---

## รู้จักครอบครัว Gemma 4 ทั้ง 5 รุ่น

ตลอดทั้งเล่ม เราจะเห็นว่า Pipeline 5 ด่านเดียวกันนี้ถูกปรับแต่งสถาปัตยกรรมยังไงให้รันได้ตั้งแต่บนมือถือ (E2B, E4B) ไปจนถึง Workstation และ Cloud (12B, 26B A4B, 31B):

| รุ่น | พารามิเตอร์ | สไตล์สถาปัตยกรรม | จำนวน Layer | Context สูงสุด | Local Window | อัตราส่วน Local : Global | ข้อมูลที่รองรับ (Native) |
|---|---|---|---:|---:|---:|---:|---|
| **Gemma 4 E2B** | 2.3B effective (5.1B รวม PLE) | Efficient (Dense + Per-Layer Embeddings) | 35 | 128K | 512 tokens | 4 : 1 | Text, Image, Audio, Video |
| **Gemma 4 E4B** | 4.5B effective (8.0B รวม PLE) | Efficient (Dense + Per-Layer Embeddings) | 42 | 128K | 512 tokens | 5 : 1 | Text, Image, Audio, Video |
| **Gemma 4 12B** | 11.95B | Unified (Encoder-free linear projection) | 48 | 256K | 1,024 tokens | 5 : 1 | Text, Image, Audio, Video |
| **Gemma 4 26B A4B** | 25.2B total / **3.8B active** | Mixture-of-Experts (8 จาก 128 routed + 1 shared) | 30 | 256K | 1,024 tokens | 5 : 1 | Text, Image, Video |
| **Gemma 4 31B** | 30.7B | Dense | 60 | 256K | 1,024 tokens | 5 : 1 | Text, Image, Video |

---

## สารบัญ

1. **[บทที่ 1: Tokenization — แปลงข้อความให้เป็นตัวเลข](./01-tokenization.md)**
   ทำไมต้องหั่นคำเป็น Subwords, กฎ Hot Path vs. Cold Path ของตาราง `262,144` ช่อง, ทำไม `<unk>` ถึงเรียกว่าข้อมูล "พัง", เลโก้ 256 UTF-8 Bytes (`ID = 238 + byte_value`), และช่องว่าง `<unusedXX>` ที่จองไว้เผื่ออนาคต
2. **[บทที่ 2: Embeddings — แปลงรหัส ID ให้มีความหมาย](./02-embeddings.md)**
   เปลี่ยน Primary Key ที่ไร้ความหมายให้เป็นพิกัดในพื้นที่ 1,536–5,376 มิติ, Cosine Similarity ฉบับโปรแกรมเมอร์, การรวมภาพ/เสียงเป็น Soft Tokens, และ Per-Layer Embeddings (PLE) ที่ช่วยประหยัด VRAM บนมือถือ
3. **[บทที่ 3: Attention & Transformer Layers — เชื่อมบริบทและคิดลึก](./03-attention-and-layers.md)**
   แก้ปัญหาคำหลายความหมายด้วย Causal Self-Attention (`Q`, `K`, `V` + RoPE + Causal Mask), GeGLU Dense vs. Mixture-of-Experts (26B A4B), และทริครับมือ 256K Context (Local/Global Attention, `K=V`, Cross-Layer KV Sharing, p-RoPE)
4. **[บทที่ 4: Sampling & Decoding — ทายคำถัดไปและเร่งสปีด](./04-sampling-and-decoding.md)**
   จาก Hidden State สู่ 262,144 Logits, Softcapping, Softmax + Temperature / Top-K / Top-P, เร่งความเร็ว ~3× ด้วย Multi-Token Prediction (MTP) และพลิกเกมด้วย DiffusionGemma ที่สร้างทั้งหน้ากระดาษพร้อมกันและแก้คำผิดย้อนหลังได้
5. **[บทที่ 5: Chat, Thinking & Tools — ร้อยทุกอย่างเข้าด้วยกัน](./05-chat-thinking-and-tools.md)**
   Chat Template & Control Tokens, ทำไม `<|think|>` ถึงทำให้โมเดลฉลาดขึ้นจากมุมมอง Compute, Multi-turn Thought Stripping, Tool Calling, และโค้ด Python ตัวอย่างที่ลองรันเองได้จริง
