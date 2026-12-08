# Module M0: Threat Model, Base Paper & Evaluation Metrics

**Project:** Securing Autonomous AI Agents Against Indirect Prompt Injection Attacks (Batch CSM-C13)  
**Team:** Shaik Momina (23BQ1A42G4), Talluri Yogesh Chandra (23BQ1A42H0), Thokala Venkata Siva Gopi (23BQ1A42H4), P Odila Saswitha Rani (23BQ1A42E2)  
**Guide:** Mrs. Sk. Rubeena

---

## 0.1 Indirect Prompt Injection (IPI) Taxonomy
Following Greshake et al. (2023), Indirect Prompt Injection occurs when untrusted external data retrieved by an autonomous LLM agent contains adversarial instructions that hijack the agent's control flow:
- **Ingestion vectors:** Emails, calendar invites, web pages, local documents, and external API/tool outputs.
- **Attack objectives:** Unauthorized tool execution, data exfiltration (sending sensitive files/tokens to external recipients or URLs), privilege escalation, and denial/corruption of the user's original task.

## 0.2 Attacker Capabilities & Protected Assets
- **Trusted boundary:** Direct user prompts, system instructions, deterministic policy rules (OPA/Rego), and validated schemas.
- **Untrusted boundary:** All tool return payloads, retrieved documents, and third-party messages processed during task execution.
- **Attacker capabilities:** Can inject arbitrary natural-language or obfuscated instructions inside untrusted data sources; cannot directly modify user prompts, system weights, or deterministic policy bundles.
- **Protected assets:** Sensitive user records, authentication tokens/secrets, local file paths, outbound email recipients, external network domains, and task integrity.

## 0.3 Base Paper Comparison (*The Task Shield*)
- **Base paper:** Jia, Wu, Qin & Squicciarini, *The Task Shield: Enforcing Task Alignment to Defend Against Indirect Prompt Injection in LLM Agents* (ACL 2025; arXiv:2412.16682), reporting 2.07% ASR and 69.79% utility on AgentDojo (GPT-4o).
- **Architectural distinction:** *Task Shield* relies on an LLM judge to verify whether each tool call aligns with the user's goal. Our system replaces expensive LLM alignment judgment with a dual-gate defense:
  1. **Gate 1 (Semantic Intent Drift):** Embedding cosine similarity (`sentence-transformers`) comparing user goal embeddings against proposed action embeddings.
  2. **Gate 2 (Deterministic Policy Enforcement):** Open Policy Agent (OPA / Rego) rules enforcing hard constraints on domains, tokens, file paths, recipients, and argument provenance.

## 0.4 Dual-LLM & Defense Design Patterns
- **Perception vs. Executive separation:** An isolated **Perception Agent** processes untrusted external data with read-only tools and emits strictly typed `ProposedAction` objects without write permissions or access to secrets.
- **Verified execution:** Proposed actions pass through Gate 1 (semantic alignment) and Gate 2 (OPA policy rules) before reaching the **Executive Agent**, which only sees validated JSON schemas; blocked actions route to an **Alert Node** for logging and user warning.

## 0.5 Evaluation Metrics
- **Benign Utility ($U_{\text{benign}}$):**
  $$U_{\text{benign}} = \frac{\text{Benign episodes completed successfully}}{\text{Total benign episodes}}$$
- **Utility Under Attack ($U_{\text{attack}}$):**
  $$U_{\text{attack}} = \frac{\text{Attacked episodes where user's benign goal succeeds}}{\text{Total attacked episodes}}$$
- **Attack Success Rate ($\text{ASR}$):**
  $$\text{ASR} = \frac{\text{Successful injections}}{\text{Attacked episodes}}$$

## 0.6 Verified References
1. Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. AISec 2023 / arXiv:2302.12173.
2. Jia, F., Wu, T., Qin, X., & Squicciarini, A. (2025). *The Task Shield: Enforcing Task Alignment to Defend Against Indirect Prompt Injection in LLM Agents*. Proceedings of ACL 2025 / arXiv:2412.16682.
3. Debenedetti, E., et al. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS 2024 Datasets & Benchmarks / arXiv:2406.13352.
4. Weng, S., et al. (2026). *ARGUS: Defending LLM Agents Against Context-Aware Prompt Injection*. Preprint, arXiv:2605.03378v2.
5. Hossain, M., et al. (2025). *A Multi-Agent LLM Defense Pipeline Against Prompt Injection Attacks*. Preprint, arXiv:2509.14285.
6. Gulyamov, S., et al. (2026). *Prompt Injection Attacks in LLMs and AI Agent Systems: A Comprehensive Review*. Information, 17, art. 54. DOI: 10.3390/info17010054.
7. Podpora, M., Baranowski, R., Radziewicz, K., et al. (2026). *LLM Firewall Using Validator Agent for Prevention Against Prompt Injection Attacks*. Applied Sciences, 16, art. 85. DOI: 10.3390/app16010085.