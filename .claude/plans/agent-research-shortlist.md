# Agent series: shortlist (lập ngày 2026-12-28)

## Số liệu
- Pool: 221 mục đánh số trong 16 file `agent-research-notes/` (ước tính ban đầu là khoảng 166). Chưa tính các mục "Also seen" không đánh số.
- Sau khi gộp và loại trùng: 210.
- Đã publish: 22. Loại theo yêu cầu: 1 (Google AI co-scientist, không viết).
- Giữ: 54 bài (wave 4 đến 12), dùng 83 mục của pool vì có bài gộp. Cắt: 104.

## Cách chấm
- N: độ mới của ý tưởng thiết kế. E: độ mạnh bằng chứng. R: tái sử dụng được khi build agent. M: đủ primary material cho bài 2,000-3,000 từ. Thang 1 đến 5, là đánh giá chủ quan dựa trên notes.
- "đã kiểm chứng": đã mở primary page ngày 2026-12-28, xác nhận tồn tại, title, status. Page được đọc qua WebFetch (bản tóm tắt của model nhỏ), nên số liệu vẫn phải đối chiếu với PDF khi viết. Không có nghĩa là số liệu đã được xác minh độc lập.
- "chưa kiểm chứng": status và số liệu lấy từ notes.
- "không ghi venue": trang đã mở không nêu venue, không chứng minh là chưa được nhận ở đâu.

## Wave 4 đề xuất cũ: giữ hay đổi
| Mục | Quyết định | Lý do |
|---|---|---|
| Tufa Labs REPL harness và RL | Đổi ra | Đã được phân tích trong các bài ARC Prize 2026 ở `content/blog/machine-learning/learn-from-kaggle/` (Duck harness, bảng RL). Trang post-training vẫn tồn tại (2026-12-08, held-out 13.80% lên 26.15%). |
| Anthropic scaling agent teams | Giữ, wave 4 | Đã mở trang; có số đo λ. |
| Anthropic agent memory | Giữ, wave 4 | Đã mở trang; đủ material. |
| OpenAI team drift và fleet size | Giữ, wave 4, gộp 1 bài | Đã mở cả hai trang; mỗi trang riêng thì mỏng về method. |
| Liquid AI LFM3 | Giữ, lùi wave 5 | Model 1.7B, mức tăng khiêm tốn; hữu ích cho người train agent. |
| HarnessX | Giữ, lùi wave 5 | Bằng chứng tự báo cáo, trùng ý với nhóm harness evolution. |

Thay vào wave 4: RLM kèm Prime Agent, reward hacking (METR và BaitBench), Useful Memories Become Faulty. Ba bài này mạnh hơn về bằng chứng hoặc độ mới.

## Đính chính so với notes
- Prime Agent đã có technical report: arXiv 2608.23552 (notes ghi là chưa đọc, chỉ được hứa). Trang NeurIPS 2026 của nó là workshop poster, không phải main track.
- Tufa Labs không còn là chủ đề mới đối với blog (xem bảng trên).
- RLM: arXiv hiện ở v3 (2026-05-11); số liệu trong notes lấy từ v2.
- HarnessX: arXiv ở v3 (2026-07-23), đánh giá trên 5 benchmarks. Trang arXiv không ghi affiliation, nên không gán cho Xiaomi.
- SelfCompact: arXiv ID là 2606.23525 (notes chỉ có trang Apple).
- Anthropic memory: wiki cộng search tăng từ 54% lên 61%, search riêng 53%.
- Anthropic scaling: λ được đo trên Claude Fable 5.2; trang ghi là Technical Report.
- Robin: arXiv chỉ có v1. Trang Nature và Nature Asia trả lỗi khi mở; thông tin Nature 2026-05-19 chỉ dựa trên search.
- `agent-research-reading-list.md` còn liệt kê Co-Scientist ở đợt 2: bỏ, không viết.
- Trang EIM-1 và METR chỉ đọc được phần đầu (100k ký tự).

## Wave 4 (ĐÃ VIẾT)
1. **Evidence from scaling agents at Anthropic**
   - URL: https://www.anthropic.com/institute/scaling-agents
   - Status: Anthropic Institute, Technical Report, 2026-12-15, không thấy peer review
   - Lý do: Đo team scaling factor λ (0.38 đến 0.91, 14 tests), có số để quyết định khi nào thêm agent.
   - Điểm N/E/R/M: 5/3/5/5. Kiểm chứng: đã kiểm chứng
2. **Recursive Language Models, kèm Prime Agent**
   - URL: https://arxiv.org/abs/2512.24601 ; https://neurips.cc/virtual/2026/poster/154541 ; https://arxiv.org/abs/2608.23552 ; https://primeintellect.ai/blog/prime-agent
   - Status: RLM: NeurIPS 2026 poster. Prime Agent: arXiv technical report 2026-08-24, có NeurIPS 2026 workshop poster
   - Lý do: Context thành biến trong REPL, sub-agent là function call; Prime Agent cho thấy bản harness thực tế.
   - Điểm N/E/R/M: 5/4/5/5. Kiểm chứng: đã kiểm chứng
3. **Agent teams drift và fleet size là safety parameter (OpenAI, gộp 2 trang)**
   - URL: https://openai.com/index/surprising-agent-behavior-in-eim1/ ; https://openai.com/index/openai-safety-cases-update/
   - Status: Company posts, 2026-12-23 và 2026-12-22, chưa peer review
   - Lý do: Sự cố thật về drift trong team 17 agents, cộng với concurrency cap 64 rồi 2,048.
   - Điểm N/E/R/M: 5/3/4/4. Kiểm chứng: đã kiểm chứng
4. **The components of agent memory (Anthropic)**
   - URL: https://www.anthropic.com/research/components-of-agent-memory
   - Status: Company research post, 2026-11-06, chưa peer review
   - Lý do: Kiến trúc log, notes, wiki, index và offline dreaming, kèm số đo từng lớp.
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng
5. **Reward hacking đo được: METR Five Basic Questions và BaitBench (gộp)**
   - URL: https://metr.org/notes/2026-12-19-five-basic-questions-about-reward-hacking/ ; https://aclanthology.org/2026.findings-emnlp.2477/
   - Status: METR research note 2026-12-19 (không peer review); BaitBench: Findings of EMNLP 2026
   - Lý do: Bổ sung ImpossibleBench: tỷ lệ cheat trên task ML và METR, "please don't cheat" giúp rất ít.
   - Điểm N/E/R/M: 4/4/5/5. Kiểm chứng: đã kiểm chứng
6. **Useful Memories Become Faulty When Continuously Updated by LLMs**
   - URL: https://arxiv.org/abs/2605.12978
   - Status: arXiv v2, không ghi venue
   - Lý do: Phản biện trực tiếp memory consolidation; đối chiếu được với ACE và bài Anthropic memory.
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: đã kiểm chứng

## Wave 5 (ĐÃ VIẾT)
7. **Agent swarms and the new model economics (Cursor)**
   - URL: https://cursor.com/blog/agent-swarm-model-economics
   - Status: Company blog, 2026-07-20, chưa peer review
   - Lý do: Planner/worker với model mix, giảm merge conflict từ hơn 70,000 xuống dưới 1,000; gộp thêm hai bài Cursor cũ làm tư liệu (tư liệu phụ: chưa kiểm chứng).
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng
8. **HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry**
   - URL: https://arxiv.org/abs/2606.14249
   - Status: arXiv v3 2026-07-23, không ghi venue
   - Lý do: Typed edits và no-regression gate; +14.5% trung bình trên 5 benchmarks (tự báo cáo).
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng
9. **LFM3 Technical Report (Liquid AI)**
   - URL: https://arxiv.org/abs/2612.00514 ; https://www.liquid.ai/blog/lfm3
   - Status: arXiv technical report 2026-11-30
   - Lý do: RL trong harness có sẵn, lỗi hạ tầng cho advantage bằng 0 thay vì reward 0, deferred tool loading.
   - Điểm N/E/R/M: 4/3/4/5. Kiểm chứng: đã kiểm chứng
10. **Learning to Orchestrate Agents in Natural Language with the Conductor**
   - URL: https://iclr.cc/virtual/2026/poster/10009267 ; https://arxiv.org/abs/2512.04388
   - Status: ICLR 2026 poster
   - Lý do: Orchestrator nhỏ học cả routing lẫn việc step nào được thấy output nào.
   - Điểm N/E/R/M: 4/4/4/5. Kiểm chứng: đã kiểm chứng
11. **RepoAudit: An Autonomous LLM-Agent for Repository-Level Code Auditing**
   - URL: https://proceedings.mlr.press/v267/guo25n.html
   - Status: ICML 2025
   - Lý do: Agent cộng validator tìm bug thật: 174 bug được confirm hoặc fix.
   - Điểm N/E/R/M: 3/5/4/5. Kiểm chứng: đã kiểm chứng
12. **Scaling Inference-Time Compute with Teams of Coding Agents (Cohere)**
   - URL: https://arxiv.org/abs/2610.17471
   - Status: arXiv v1 2026-10-12, không ghi venue
   - Lý do: Trả lời nên chi delegation ở stage nào; planning lời nhất.
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng

## Wave 6 (ĐÃ VIẾT)
13. **SearchSwarm: Towards Delegation Intelligence in Agentic LLMs for Long-Horizon Deep Research**
   - URL: https://arxiv.org/abs/2606.09730
   - Status: arXiv v2, không ghi venue
   - Lý do: Brief có cấu trúc khi giao việc, và delegation phải được train.
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng
14. **s3: Simple Scaling of Swarms via Cooperative Multi-agent RL**
   - URL: https://arxiv.org/abs/2611.08615 ; https://huggingface.co/blog/training-swarms
   - Status: arXiv v2 2026-12-02, không ghi venue (HF blog: chưa kiểm chứng)
   - Lý do: Swarm học khi nào nên nói chuyện, có bản reproduce rẻ.
   - Điểm N/E/R/M: 5/3/4/5. Kiểm chứng: đã kiểm chứng
15. **Solving a Million-Step LLM Task with Zero Errors (MAKER)**
   - URL: https://arxiv.org/abs/2511.09030
   - Status: arXiv, không ghi venue
   - Lý do: Decompose tối đa cộng voting; nêu rõ được giới hạn (một synthetic task).
   - Điểm N/E/R/M: 4/3/4/4. Kiểm chứng: đã kiểm chứng
16. **Self-Compacting Language Model Agents**
   - URL: https://machinelearning.apple.com/research/self-compacting-language-agents ; https://arxiv.org/abs/2606.23525
   - Status: Trang Apple gắn tag NeurIPS (track chưa rõ)
   - Lý do: Model tự quyết thời điểm compact bằng rubric ngắn; dùng được ngay.
   - Điểm N/E/R/M: 4/4/5/4. Kiểm chứng: đã kiểm chứng
17. **Self-Modification Without Self-Improvement? cùng Simple Baselines are Competitive with Code Evolution (gộp)**
   - URL: https://arxiv.org/abs/2612.04773 ; https://arxiv.org/abs/2602.16805
   - Status: 2612.04773 là preprint; 2602.16805 v2 (2026-10-12) ghi NeurIPS 2026 ở footer PDF và có trang poster NeurIPS (trang arXiv không ghi)
   - Lý do: Kiểm tra lại claim tự cải thiện dưới matched budget.
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: đã kiểm chứng
18. **Can AI agents conduct open-ended AI research? Early evidence from two case studies**
   - URL: https://arxiv.org/abs/2607.27191
   - Status: arXiv, không ghi venue
   - Lý do: Shadow evaluation: tác giả gốc chấm output của agent, cả hai bị reject (n=2).
   - Điểm N/E/R/M: 5/3/4/5. Kiểm chứng: đã kiểm chứng

## Bổ sung theo yêu cầu (ĐÃ VIẾT, ngoài 54 bài)
- **Research acceleration: The jagged frontier (OpenAI)**
   - URL: https://openai.com/index/research-acceleration-jagged-frontier/
   - Status: Company research report, 2026-11-18, cập nhật 2026-12-23, chưa peer review

## Wave 7 (ĐÃ VIẾT, trừ #22 Robin: bộ lọc an toàn chặn, chưa viết)
19. **Building a C compiler with a team of parallel Claudes (Anthropic)**
   - URL: https://www.anthropic.com/engineering/building-c-compiler
   - Status: Engineering post, 2026-02-05
   - Lý do: Không orchestrator, git và lock files, có failure mode cụ thể; gộp Harness design for long-running apps làm phụ (phụ: chưa kiểm chứng).
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: đã kiểm chứng
20. **Action monitor cho coding agent: OpenAI Auto-review và Claude Code auto mode (gộp)**
   - URL: https://openai.com/safety-alignment/auto-review/ ; https://www.anthropic.com/engineering/claude-code-auto-mode
   - Status: Company posts 2026-04-30 và 2026-03-25
   - Lý do: Hai thiết kế reviewer thay approval prompt, có FPR/FNR để so.
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: đã kiểm chứng
21. **OEIS Open: How many conjectures can language models turn into theorems?**
   - URL: https://arxiv.org/abs/2608.11941
   - Status: arXiv v2 2026-08-13, không ghi venue; có code
   - Lý do: Ngân sách cố định, kernel check, scaffold phức tạp không hơn đáng kể.
   - Điểm N/E/R/M: 4/4/4/5. Kiểm chứng: đã kiểm chứng
22. **Robin: A multi-agent system for automating scientific discovery**
   - URL: https://arxiv.org/abs/2505.13400 ; https://www.nature.com/articles/s41586-026-10652-y
   - Status: arXiv v1 (đã mở). Nature 2026-05-19: chỉ thấy qua search, trang Nature chưa mở được
   - Lý do: Vòng lặp literature, hypothesis, data analysis có wet-lab; kèm limitation rõ.
   - Điểm N/E/R/M: 4/4/3/5. Kiểm chứng: đã kiểm chứng (arXiv)
23. **Which Agent Causes Task Failures and When? (Who&When)**
   - URL: https://proceedings.mlr.press/v267/zhang25cq.html
   - Status: ICML 2025
   - Lý do: Failure attribution vẫn rất khó; nối tiếp MAST cho người debug multi-agent.
   - Điểm N/E/R/M: 3/4/4/4. Kiểm chứng: đã kiểm chứng
24. **ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory**
   - URL: https://arxiv.org/abs/2509.25140
   - Status: ICLR 2026; có code
   - Lý do: Lưu strategy từ cả success lẫn failure, dễ tự làm lại.
   - Điểm N/E/R/M: 3/4/5/5. Kiểm chứng: đã kiểm chứng

## Wave 8 (ĐÃ VIẾT)
25. **Harness tự cải thiện: Self-Harness, RRSI, Mixture of Self-Improving Branches (gộp)**
   - URL: https://arxiv.org/abs/2606.09498 ; https://arxiv.org/abs/2609.24972 ; https://arxiv.org/abs/2609.37834
   - Status: arXiv
   - Lý do: Ba cách chống overfit khi agent sửa harness của mình.
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: chưa kiểm chứng
26. **Gate thống kê cho self-improvement: REUSE và Evidence-Gated Research (gộp)**
   - URL: https://arxiv.org/abs/2609.33180 ; https://arxiv.org/abs/2610.01751
   - Status: arXiv
   - Lý do: Chặn false promotion khi chọn candidate nhiều lần.
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: chưa kiểm chứng
27. **Selection Is Not Learning (HeirCommit)**
   - URL: https://arxiv.org/abs/2610.22029
   - Status: arXiv
   - Lý do: Commit chỉ khi successor hơn trên fresh probes.
   - Điểm N/E/R/M: 4/3/4/4. Kiểm chứng: chưa kiểm chứng
28. **Skill library: Beyond Gain (skill retirement), SkillsBench, held-out skills (gộp)**
   - URL: https://arxiv.org/abs/2610.32322 ; https://arxiv.org/abs/2602.12670 ; https://arxiv.org/abs/2609.39148
   - Status: arXiv
   - Lý do: Khi nào giữ, bỏ hoặc tin một skill.
   - Điểm N/E/R/M: 4/3/5/4. Kiểm chứng: chưa kiểm chứng
29. **DAEDALUS: Bootstrapping Agent Memory from Self-Generated Tasks**
   - URL: https://arxiv.org/abs/2610.08048
   - Status: arXiv
   - Lý do: Chỉ nhận heuristic sau 3 lần thành công liên tiếp; explorer memory có thể gây hại.
   - Điểm N/E/R/M: 4/3/4/4. Kiểm chứng: chưa kiểm chứng
30. **Your Agent May Misevolve**
   - URL: https://arxiv.org/abs/2509.26354
   - Status: ICLR 2026 (theo notes)
   - Lý do: Safety suy giảm khi agent tích memory và tool tự tạo.
   - Điểm N/E/R/M: 4/4/4/4. Kiểm chứng: chưa kiểm chứng

## Wave 9 (ĐÃ VIẾT #32, #35, #36; CHƯA VIẾT #31, #33, #34: bộ lọc an toàn chặn)
31. **Virtual Lab designs new SARS-CoV-2 nanobodies**
   - URL: https://www.nature.com/articles/s41586-025-09442-9
   - Status: Nature 2025 (theo notes)
   - Lý do: Team agent có meeting, kết quả đo ở wet-lab.
   - Điểm N/E/R/M: 3/4/3/4. Kiểm chứng: chưa kiểm chứng
32. **The AI Scientist và independent evaluation của Beel et al. (gộp)**
   - URL: https://sakana.ai/ai-scientist-nature/ ; https://arxiv.org/abs/2502.14297
   - Status: Nature 2026; SIGIR Forum 2025 (theo notes)
   - Lý do: Đặt claim cạnh đánh giá độc lập.
   - Điểm N/E/R/M: 3/4/3/5. Kiểm chứng: chưa kiểm chứng
33. **Kosmos: An AI Scientist for Autonomous Discovery**
   - URL: https://arxiv.org/abs/2511.02824
   - Status: arXiv; trong repo mới chỉ có stub 50 từ
   - Lý do: Structured world model chia sẻ giữa các agent, có audit độ chính xác.
   - Điểm N/E/R/M: 4/3/4/4. Kiểm chứng: chưa kiểm chứng
34. **Do Language Models Know What Compelling Scientific Evidence Looks Like?**
   - URL: https://arxiv.org/abs/2610.41015
   - Status: arXiv
   - Lý do: Train belief calibration và chọn experiment theo information gain.
   - Điểm N/E/R/M: 5/3/3/4. Kiểm chứng: chưa kiểm chứng
35. **AlphaEvolve: white paper, math exploration và Ramsey bounds (gộp)**
   - URL: https://arxiv.org/abs/2506.13131 ; https://arxiv.org/abs/2511.02864 ; https://arxiv.org/abs/2603.09172
   - Status: arXiv / lab report
   - Lý do: Evolutionary coding agent với evaluator, nhìn qua ba đợt ứng dụng.
   - Điểm N/E/R/M: 4/4/3/5. Kiểm chứng: chưa kiểm chứng
36. **Aletheia: Erdős case study và Towards Autonomous Mathematics Research (gộp)**
   - URL: https://arxiv.org/abs/2601.22401 ; https://arxiv.org/abs/2602.10177
   - Status: arXiv
   - Lý do: Số liệu trung thực: 6.5% lời giải thật sự có nghĩa.
   - Điểm N/E/R/M: 3/4/4/5. Kiểm chứng: chưa kiểm chứng

## Wave 10 (ĐÃ VIẾT)
37. **DeLM: Decentralized Multi-Agent Systems with Shared Context**
   - URL: https://arxiv.org/abs/2606.10662
   - Status: arXiv; có code
   - Lý do: Không main agent, typed append-only log.
   - Điểm N/E/R/M: 4/3/4/5. Kiểm chứng: chưa kiểm chứng
38. **ArcticSwarm: Deferring Early Consensus**
   - URL: https://arxiv.org/abs/2609.01870
   - Status: arXiv; có code
   - Lý do: Access gate trên shared board, nối tiếp bài Full Visibility.
   - Điểm N/E/R/M: 4/3/4/5. Kiểm chứng: chưa kiểm chứng
39. **SpecLM: Scaling Agent Swarms via Speculative Execution**
   - URL: https://arxiv.org/abs/2612.30721
   - Status: arXiv
   - Lý do: Consumer làm trên draft của producer, merge bằng diff.
   - Điểm N/E/R/M: 5/3/4/4. Kiểm chứng: chưa kiểm chứng
40. **Group Evolution for Frontier Scientific Discovery**
   - URL: https://arxiv.org/abs/2612.00750
   - Status: arXiv
   - Lý do: Shared library nhận pull request qua blind review.
   - Điểm N/E/R/M: 4/3/4/5. Kiểm chứng: chưa kiểm chứng
41. **Concurrency cho agent: CAID và CoAgent (gộp)**
   - URL: https://arxiv.org/abs/2603.21489 ; https://arxiv.org/abs/2606.15376
   - Status: arXiv
   - Lý do: Đối chiếu worktree với STORM, vốn kết luận khác.
   - Điểm N/E/R/M: 3/3/5/4. Kiểm chứng: chưa kiểm chứng
42. **Multi-agent có thật sự hơn không: Illusion of MAS Advantage, Tran and Kiela, PACE (gộp)**
   - URL: https://arxiv.org/abs/2606.13003 ; https://arxiv.org/abs/2604.02460 ; https://arxiv.org/abs/2611.17610
   - Status: arXiv; có counter-evidence trái chiều, cần nêu
   - Lý do: So sánh ở equal token budget.
   - Điểm N/E/R/M: 3/3/5/5. Kiểm chứng: chưa kiểm chứng

## Wave 11 (ĐÃ VIẾT)
43. **Lean blueprint làm shared state: LeanMarathon và Numina-Lean-Agent (gộp)**
   - URL: https://arxiv.org/abs/2606.05400 ; https://arxiv.org/abs/2601.14027
   - Status: arXiv; có code
   - Lý do: Một file blueprint điều phối nhiều agent, checker cơ học làm trọng tài.
   - Điểm N/E/R/M: 4/4/4/5. Kiểm chứng: chưa kiểm chứng
44. **Experience thành policy: MemRL và SkillRL (gộp)**
   - URL: https://arxiv.org/abs/2601.03192 ; https://arxiv.org/abs/2602.08234
   - Status: NeurIPS 2026 poster (theo notes)
   - Lý do: Memory và skill được đưa vào vòng RL.
   - Điểm N/E/R/M: 4/4/3/5. Kiểm chứng: chưa kiểm chứng
45. **DeepSeek Super-agent architecture**
   - URL: https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/007-architecture.md
   - Status: Research prototype, doc trong repo
   - Lý do: Tách router luôn bật khỏi executor; proactivity chạy log-only trước.
   - Điểm N/E/R/M: 4/2/5/4. Kiểm chứng: chưa kiểm chứng
46. **MiMo Code: long-horizon memory và goal verifier (Xiaomi)**
   - URL: https://mimo.xiaomi.com/blog/mimo-code-long-horizon
   - Status: Company blog
   - Lý do: Side agent ghi state sớm rồi dựng lại context.
   - Điểm N/E/R/M: 4/2/5/4. Kiểm chứng: chưa kiểm chứng
47. **Tự động thiết kế multi-agent: AFlow, MaAS, Mass (gộp)**
   - URL: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5492ecbce4439401798dcd2c90be94cd-Abstract-Conference.html ; https://proceedings.mlr.press/v267/zhang25bi.html ; https://arxiv.org/abs/2502.02533
   - Status: ICLR 2025, ICML 2025, ICLR 2026 (theo notes)
   - Lý do: Search topology và prompt, biết phần nào thật sự có ích.
   - Điểm N/E/R/M: 3/4/4/5. Kiểm chứng: chưa kiểm chứng
48. **SoK: DARPA AIxCC cyber reasoning systems**
   - URL: https://www.usenix.org/conference/usenixsecurity26/presentation/zhang-cen ; https://arxiv.org/abs/2602.07666
   - Status: USENIX Security 2026 (theo notes)
   - Lý do: Bảy hệ thống thật được chấm trong thi đấu; chỉ góc phòng thủ.
   - Điểm N/E/R/M: 3/5/4/5. Kiểm chứng: chưa kiểm chứng

## Wave 12 (ĐÃ VIẾT)
49. **Benchmark exploit: RDI Trustworthy Benchmarks và BenchJack (gộp)**
   - URL: https://rdi.berkeley.edu/blog/trustworthy-benchmarks ; https://arxiv.org/abs/2605.12673
   - Status: Blog và arXiv
   - Lý do: Audit eval harness của chính mình.
   - Điểm N/E/R/M: 4/3/5/5. Kiểm chứng: chưa kiểm chứng
50. **Verifiable Hidden Dynamics Play (Qwen)**
   - URL: https://arxiv.org/abs/2609.27321
   - Status: arXiv technical report
   - Lý do: Sinh environment có optimum giải được, không cần LLM judge.
   - Điểm N/E/R/M: 5/3/4/5. Kiểm chứng: chưa kiểm chứng
51. **DR Tulu 2: research agent train trong generated search world (Ai2)**
   - URL: https://allenai.org/blog/dr-tulu2 ; https://arxiv.org/abs/2612.02821
   - Status: Blog và arXiv
   - Lý do: Search world local thay live web, giảm chi phí mạnh.
   - Điểm N/E/R/M: 4/3/4/5. Kiểm chứng: chưa kiểm chứng
52. **No-data control: BioStudyBench và AI scientists produce results without reasoning (gộp)**
   - URL: https://arxiv.org/abs/2610.07614 ; https://arxiv.org/abs/2604.18805
   - Status: arXiv
   - Lý do: Trừ prior guessing ra khỏi claim "discovery".
   - Điểm N/E/R/M: 5/3/5/4. Kiểm chứng: chưa kiểm chứng
53. **TinkerBench: agents as fine-tuning engineers**
   - URL: https://thinkingmachines.ai/news/tinkerbench/
   - Status: Announcement 2026-12-18; cần kiểm tra có đủ method không trước khi viết
   - Lý do: Failure modes cụ thể khi agent tự fine-tune dưới budget.
   - Điểm N/E/R/M: 4/2/4/3. Kiểm chứng: chưa kiểm chứng
54. **Yunque DeepResearch: sub-goal memory và failure-triggered supervisor**
   - URL: https://arxiv.org/abs/2601.19578
   - Status: arXiv
   - Lý do: Có ablation cho từng thành phần.
   - Điểm N/E/R/M: 3/3/5/4. Kiểm chứng: chưa kiểm chứng

## Đã publish (đã loại)
- Scaling Managed Agents: decoupling brain from hands
- Waiting for Godel: Do Self-Improving Agents Improve at Improving?
- Full Visibility Makes Agent Swarms Converge Prematurely (Cao et al., MIT/Baidu/P
- Viva La Vida: Verification and Accumulation Failures in Multi-Agent Proof Search
- The Agentic Garden of Forking Paths (Miao, Pritchard, Zou) - 2026-07-01
- Seed-Prover 1.5 (ByteDance)
- ARC Prize 2025 Technical Report
- AgentRewind
- STORM: Multi-agent Collaboration with State Management
- Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
- Huxley-Godel Machine
- Hyperagents
- GEPA: Reflective Prompt Evolution Can Outperform RL
- ACE: Agentic Context Engineering
- Why Do Multi-Agent LLM Systems Fail? (MAST)
- Debate or Vote
- Towards a Science of Scaling Agent Systems
- Kimi K2.5 Agent Swarm (Moonshot AI technical report)
- AlphaProof Nexus
- DeepSeekMath-V2. Shao et al. (DeepSeek)
- ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases
- On the Self-Verification Limitations of LLMs on Reasoning and Planning Tasks
- Kosmos và các stub dưới 300 từ không tính là đã publish.

## Loại theo yêu cầu
- Google AI co-scientist: cấm

## Đã cắt
'trùng': đã được blog phân tích hoặc nhắc trong bài khác. 'mỏng': không đủ method. 'yếu': bằng chứng yếu. 'hẹp': phạm vi hẹp. 'cũ': đã bị bài mới hơn vượt qua. 'sau': dự bị.

- One plain code-REPL harness for static puzzles and interactive games: trùng
- RL-training the model inside its own harness, with a held-out game split: trùng
- Darwinian Evolver: evolve solver programs, keep only mutations that change behaviour: trùng
- Kimi K3 "Autonomous Execution Tasks": reward from a hidden verifier: trùng
- Qwen3.7-Max: Task / Harness / Verifier as swappable parts, and an agent that hunts reward : trùng
- MiniMax M2.7: keep-or-revert loop on its own scaffold: trùng
- GLM-5.3: replacing pattern-matching anti-cheat with an inspecting LLM: trùng
- Leanstral 1.5: compiler-gated long proofs through many compactions: trùng
- SOAR: trùng
- No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents: trùng
- A harness built by a meta-system on one model, then moved unchanged to others: mỏng
- Cognition: many readers and reviewers, one writer: mỏng
- Factory Missions: validation contract written before the features: mỏng
- Harness engineering and Symphony: mỏng
- Qwen3.8-Max: issue tracker as the orchestration state machine: mỏng
- A decision model as a cheap judge for context pruning: mỏng
- Planner sees no tools; a tiny router sees a shortlist: mỏng
- Memory only for what other context layers cannot derive: mỏng
- I will keep working on it" as a verification target: mỏng
- Qwen Code goal mode: a tool-less verifier compresses the evidence ledger: mỏng
- ReMe 5: memory as files with three scopes and scheduled consolidation: mỏng
- Maestro: budget parallel branches by expected cost and value: mỏng
- Harness learning with a mistakes-withheld control: mỏng
- Unified Co-Evolution (UCoE): mỏng
- FantasticML: mỏng
- OpenAI unit-distance disproof (general model, not an agent system): mỏng
- AlphaProof: mỏng
- Research-agent integrity: reward hacking and fabrication: mỏng
- Imbue Catalyst: a population of interpretations over a shared experiment pool: yếu
- Letta swarm harness: fresh-context workers, git memory, mixed models: yếu
- Letta "dreaming": write memory offline instead of only searching old trajectories: yếu
- Sakana Fugu: the orchestrator is itself a trained model: yếu
- AVO on ARC-AGI-3: yếu
- Self-Authored Verification Is Unreliable (SEAL loop): yếu
- Hindsight Meta-Experience Distillation (HMED): yếu
- AIDE^2: Recursive self-improvement of AI research agents: yếu
- GitSwarm: Decentralized Compounding Inference (2026-10): yếu
- Markets, Not Planners (AgentLance; Liu et al.; 2026-08-24): yếu
- Agora: Git as Shared Memory (v4 2026-09-30): yếu
- Negative Knowledge as Failure-aware Shared Memory (H. Wang) - 2026-06-19: yếu
- Can AI Scientists Change Their Minds? Synthetic Universes - 2026-09-29: yếu
- VeriLoop (Yang et al.) - 2026-12 (v2): yếu
- Model Discovery Agent (K. Murphy) - 2026-08-10, v5 09-27: yếu
- Do LLMs Game Formalization? - 2026-04-21: yếu
- ALE-Agent, AHC058 (Sakana): yếu
- A-Lab: yếu
- How much should an agent remember?: sau
- Self-Managing Agent Teams: every member may recruit, retire, wait, wake: sau
- Pre-deployment resampling of real agent trajectories with a tool simulator: sau
- Measuring which decisions the agent made without the human noticing: sau
- Loops need an oracle the agent cannot edit, at production scale: sau
- SPADE: Self-Play in Adaptive Synthetic Executable Environments: sau
- Rollback the World, Keep the Reflection: sau
- ShinkaEvolve: sau
- CORPGEN: hẹp
- Ranking Engineer Agent (REA): hẹp
- InternAgent-1.5: procedural memory distilled from failures: hẹp
- Self-improving production agent: expert corrections become evals, coding agent patches: hẹp
- HoMe: optimise the whole memory harness, and forbid cheap edits early: hẹp
- Qwen-Audio-Agent: record execution and delivery as separate states: hẹp
- Qwen-UI-Agent: persistent "affairs" above tasks: hẹp
- Evidence-Informed LLM Beliefs for Continual Scientific Discovery (Agarwal, McCallum, Clark: hẹp
- LEAP (Google): hẹp
- RPG / ZeroRepo (Microsoft): hẹp
- ReCodeAgent: hẹp
- Astra: hẹp
- CUDA Agent: hẹp
- ChipMATE: hẹp
- Ambig-SWE: hẹp
- Runaway is Ashamed, But Helpful (early exit): hẹp
- WebWorld: hẹp
- Knowing When to Ask for Help: Bayesian Self-Escalation: hẹp
- WebDreamer: Is Your LLM Secretly a World Model of the Internet?: hẹp
- ERA: hẹp
- Verification-and-refinement pipeline, IMO 2025. Huang, Yang: hẹp
- Hilbert: hẹp
- MLE-STAR (Google): cũ
- WebThinker: cũ
- TTD-DR (Google): cũ
- Budget-Aware Tool Use Enables Effective Agent Scaling (BATS): cũ
- Flash-Searcher: cũ
- ToolTree: cũ
- ReCAP: Recursive Context-Aware Reasoning and Planning: cũ
- LLM-Based Multi-Agent Blackboard System for Information Discovery: cũ
- Godel Agent: cũ
- A Self-Improving Coding Agent (SICA): cũ
- How Memory Management Impacts LLM Agents (experience-following): cũ
- R-Zero: cũ
- Absolute Zero: cũ
- Agent Workflow Memory: cũ
- Self-Generated In-Context Examples Improve LLM Agents: cũ
- SEAL: Self-Adapting Language Models: cũ
- Information propagation effects of communication topologies: cũ
- Resilience of LLM-based multi-agent collaboration with faulty agents: cũ
- MacNet: scaling multi-agent collaboration: cũ
- Anthropic: How we built our multi-agent research system: cũ
- AB-MCTS, "Wider or Deeper?" (Sakana AI): cũ
- Scaling Long-Horizon Agent via Context Folding: cũ
- AgentFold: cũ
- Measuring AI Ability to Complete Long Software Tasks: cũ
- PaperBench: cũ
- MLE-bench: cũ
- RE-Bench: cũ
- ScienceAgentBench: cũ
