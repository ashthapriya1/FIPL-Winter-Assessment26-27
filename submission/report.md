---
candidate_name: "Ashtha Priya"
github_repo: "https://github.com/ashthapriya1/FIPL-Winter-Assessment26-27"
llm_models: ["Google(Gemini), gemini-3.1-flash-lite, Ticket analysis, classification, solution generation and developer routing"]                
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"           
retrieval: "Hybrid (BM25 (exact error-code search) + semantic vector search) with cosine similarity and RRF"                
storage: ["JSON files, plain text module documents and persistent Numpy index" ]                  
extensions_built: ["mcp: Stdio and Streamable HTTP; smarter_retrieval: Hybrid Search and combined through RRF; better_testing: 219 automated tests and synthetic test cases; safety: Grounding, RBAC, input validation and safe manual fallback; cost_speed: Prompt compression (less tokens use), timeout handling "]          
avg_cost_usd_per_ticket: 0.0006  
p95_latency_seconds: "Approximately 4.414"     
---


# Report

## 1. Summary
I built an AI-powered ERP support ticket assistant that automates ticket analysis, checks information sufficiency and determines whether AI can resolve the issue or human intervention is needed. I implemented Hybrid RAG for evidence-based solutions, response validation and RBAC to protect confidential technical information. I used MCP for tool integration through stdio and Streamable HTTP, and Docker for portable, containerized execution. The system also handles API timeouts and provides manual fallback when necessary.

## 2. Architecture
```mermaid
flowchart TD
    A[ERP Support Ticket]
    B[Input Validation]
    C[Historical Tickets and Module Notes]
    D[BM25+ and MiniLM Embeddings]
    E[Hybrid Retrieval and RRF]
    F[Prompt Builder]
    G[Gemini 3.1 Flash-Lite]
    H[Schema Validation and Grounding]
    I[Prediction Output]
    J[Role Based Access Control]
    K[Client View]
    L[Assigned Developer View]
    
    C --> D
    A --> B
    D --> E
    B --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    J --> L
```
Actual ticket journey — T-20004
1. Input: HR and payroll support issue.
2. Retrieval: Five relevant historical sources      retrieved.
3. Ranking: T-10053 ranked highest with relevance 0.7692.
4. Analysis: Clear, AI-solvable, but requires developer intervention.
5. Grounding: One citation accepted, zero rejections.
6. Access control: Client receives escalation message; assigned developer can access            technical repair steps.
7. Performance: 1.566 seconds, estimated cost $0.000583, overall confidence 85%.

When we compare it with a standalone LLM: It has company-specific knowledge, verifiable evidence, controlled information access and reliable failure handling.

## 3. How it decides
- R1(Solvability): To decide whether a ticket can be resolved by AI, the system uses      relevant historical tickets and module documentation retrieved from the knowledge base. Gemini analyses the available information and checks whether there is enough evidence to provide a reliable solution. If the available information is insufficient or manual intervention is required, the system avoids generating an unsupported solution.

- R2(Clarity): The system checks whether the customer has provided enough information to understand the issue. For example, a ticket saying “ERP is not working” does not provide sufficient details. In such cases, Gemini identifies the missing information and generates relevant clarification questions instead of making assumptions.

- R4(Developer routing): The system differentiates between functional and technical issues based on the ticket description and retrieved evidence. Functional issues, such as incorrect configuration or ERP usage, can generally be handled without a developer, whereas software bugs or backend failures may require developer involvement. The generated structured output is then validated using Python.

- R5(Access control): I implemented role-based access control at the application level rather than depending entirely on LLM instructions. The technical fix is visible only when the user's role is developer and their identity matches the assigned developer, with both identities being non-empty. For all other users, the technical fix is hidden. Currently, user identities are simulated through the CLI, and production-level authentication is not implemented.

Overall, Gemini handles the analysis and decision-making, while Python ensures output validation and access control.


## 4. Finding the right sources
I implemented hybrid retrieval to find relevant information from 60 historical support tickets and 5 ERP module documents. Practice tickets are excluded from the knowledge base to prevent data leakage.

The system combines BM25 keyword search and semantic search. BM25 finds exact matches, such as error codes and configuration names, while semantic search uses the 'all-MiniLM-L6-v2' embedding model and cosine similarity to identify sources with similar meanings. Reciprocal Rank Fusion (RRF) combines both rankings, with additional priority given to exact error-code and configuration matches.

I chose this approach because keyword search alone may miss similar issues described differently, while semantic search alone may overlook exact technical identifiers. Retrieving only relevant sources also reduces unnecessary token consumption, cost and latency.

During testing, the system achieved a retrieval hit rate of 93.33% (14/15) and a citation hit rate of 80% (12/15).

## 5. Techniques and why
| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid RAG (BM25 + semantic search + RRF) | Keyword-only search | To find both exact technical matches and similar issues described differently. | 93.33% retrieval hit rate (14/15). |
| Structured output and citation verification | Free-text LLM responses | To ensure consistent, machine-readable responses and reduce unsupported claims. | Citation hit rate improved from 46.67% to 80% across baseline and optimized runs. |
| Role-based access control (RBAC) | LLM-based access restrictions | To prevent unauthorized access without depending on the LLM to follow security instructions. | All 5 role and assignment scenarios passed. |
| Prompt optimization | Sending lengthy documents to the LLM | To reduce unnecessary token usage, response time and API cost. | Prompt size reduced by 67%, average latency from 4.64s to 2.74s, and estimated cost from $0.00133 to $0.00062. |
| Model Context Protocol (MCP) | CLI-only application | To make the assistant accessible to compatible AI applications through standardized tools. | Both stdio and Streamable HTTP transports successfully tested. |

## 6. Results
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.6154 |
| technical_routing_f1 | 0.8889 |
| citation_hit_rate | 0.8 |
| avg_cost_usd_per_ticket | 0.0006 |

I evaluated the system on 20 practice tickets. All predictions were completed within 15 seconds, with an average latency of 2.74 seconds and no API or validation failures. However, I identified the following areas for improvement:

- T-20018: The system marked a missing posted bill issue as unclear, although the problem was sufficiently described. It treated the missing document number as essential information. I would improve the clarity logic by distinguishing between information needed to understand an issue and information needed to investigate it further.

- T-20019: An inventory stock discrepancy was incorrectly classified under finance. The system appears to have relied too heavily on the module provided in the input. I would give more importance to the ticket description and retrieved evidence when identifying the module.

- T-20020: A leave balance discrepancy was incorrectly routed to the technical team instead of functional support. The retrieved historical ticket may have influenced this decision despite describing a different issue. I would improve evidence relevance checks and require stronger justification before technical escalation.

Overall, the system performed well on solvability and response time, but clarity detection and evidence-based classification need further improvement.


## 7. Limitations and next steps
One of the main limitations of my system is clarity detection, with an F1 score of 61.54%. The system sometimes treats optional information as necessary. The citation hit rate of 80% also shows that retrieved evidence is not always used effectively. Other limitations include dependency on Gemini API availability, a small knowledge base, simulated user identities and evaluation on only 20 practice tickets.

If I had one more week, I would focus on improving clarification logic, implementing retrieval reranking, adding production-level authentication and testing the system on a larger dataset. I would also explore PostgreSQL with pgvector to support a growing knowledge base.

During development, I assumed that the customer-provided ERP module was a hint rather than always being correct. I preferred manual review over generating unsupported solutions, required exact developer identity matching for restricted access, and estimated API costs using configured token pricing.

