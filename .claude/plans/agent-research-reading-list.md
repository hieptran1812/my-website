# Kế hoạch: series phân tích paper về Agent

Research đã xong. Có 34 bài chính đã kiểm chứng và 72 ghi chú mới chưa kiểm chứng, chưa loại trùng.

## Bước 1: chốt danh sách
1. Chép ghi chú ra khỏi thư mục tạm, vì nó có thể bị xóa: `/private/tmp/claude-501/s/506629348718/scratchpad/` và `/private/tmp/claude-501/s/105326357861/scratchpad/`.
2. Kiểm chứng và loại trùng 72 ghi chú mới.
3. Lưu danh sách đầy đủ vào `.claude/plans/agent-research-reading-list.md` trong repo.

## Quy cách mỗi bài
- `paper-writer`, 2.000 đến 3.000 từ, đọc PDF gốc, có hình từ paper và sơ đồ vẽ thêm.
- Thư mục `content/blog/paper-reading/ai-agent/`, tag `agent`.
- Preprint và báo cáo công ty phải ghi rõ là chưa peer review.

## Đợt 1: tự cải thiện (ĐÃ XONG, commit 8b460d48)
- Darwin Gödel Machine, Huxley-Gödel Machine, ACE, GEPA, Hyperagents (NeurIPS 2026 poster), Waiting for Gödel

## Đợt 2: kiểm chứng và phản biện (ĐÃ XONG 5 bài; Co-Scientist chưa viết, bị bộ lọc an toàn chặn)
- Why Do Multi-Agent LLM Systems Fail?
- Debate or Vote
- Self-Verification Limitations of LLMs
- AlphaProof Nexus
- Co-Scientist
- ImpossibleBench

## Còn lại từ danh sách cũ
- Science of Scaling Agent Systems (viết đầy đủ từ stub)
- Conductor (ICLR 2026)
- RepoAudit (ICML 2025)

## Đợt 3 (ĐÃ XONG, gồm cả Science of Scaling)
- Waiting for Gödel: agent tự cải thiện có giỏi "cải thiện" hơn không
- Full Visibility Makes Agent Swarms Converge Prematurely
- Viva La Vida: lỗi kiểm chứng trong multi-agent proof search
- The Agentic Garden of Forking Paths
- STORM: chống ghi đè trong workspace chung
- AgentRewind: checkpoint và quay lui

## Đợt 4 đề xuất: thiết kế agent từ các lab (chưa viết)
- Tufa Labs: REPL harness và RL trong harness (ARC-AGI)
- Anthropic: scaling agent teams
- Anthropic: agent memory ("dreaming")
- Letta: swarm harness với git memory
- HarnessX: agent đề xuất sửa harness, kiểm tra no-regression
- SearchSwarm: brief có cấu trúc khi giao việc
- Ghi chú đầy đủ: agent-research-notes/l1, l2, l3 (36 mục, chưa kiểm chứng độc lập)

## Đợt 5 trở đi
- Khoảng 6 bài mỗi đợt, theo nhóm: tự cải thiện, swarm, khoa học, giải bài toán phức tạp, đánh giá.
- DeepSeekMath-V2 đã viết, bỏ qua.

## Cách chạy
- Mỗi đợt một session mới. Commit và push theo đợt, chỉ file của đợt đó. Ảnh lên R2.
