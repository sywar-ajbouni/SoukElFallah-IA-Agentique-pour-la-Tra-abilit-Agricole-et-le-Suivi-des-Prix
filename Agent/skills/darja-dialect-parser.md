---
name: DarjaDialectParserSkill
description: Turn a Tunisian Darja / Arabizi / French message into a validated intent (governorate, product, quantity kg, urgency, language).
---
# DarjaDialectParserSkill
- Class: `agent/skills/tunisovereign_skills.py::DarjaDialectParserSkill(llm).execute(raw_text)`.
- The LLM returns JSON; Pydantic (`DarjaIntent`) validates enums and finite positive quantity.
- On invalid output the validation error is sent back once; a second failure raises `ValueError`.
- A quantity is never invented: `requested_quantity` is `None` unless the message states one.
- Tests: `DarjaDialectParserSkillTests`.
