# Agent Runtime

一个基于 Restate 的常驻型 agent 运行时：持久的"脑"拥有状态与上下文，一次性的"手"执行不可信的工作，多个 agent 之间可以互相派活。

## Language

### 核心单元

**Conversation**:
一个拥有自己的转录和上下文的持久单元，运行时只有这一种持久单元。不带角色含义。
_Avoid_: Session, Cell, Thread, Agent（指这个单元本身时）

**Agent**:
一个用模型进行工作的对话：用户直接打交道的 Agent，以及它派生的 Child，都是 Agent。
_Avoid_: Bot, Assistant, Worker

**Transcript**:
一个对话的全部条目。条目只增不改，压缩也不删除任何条目。
_Avoid_: History, Log, Messages（指整体时）

**Entry**:
转录里的一条不可变记录，例如一条用户消息、一次模型响应、一次工具结果、一个 Checkpoint。
_Avoid_: Record, Event（指转录条目时）, Item

**Run**:
从一个输入开始，到给出回答、被停止或失败为止的一串 Step。一个对话同一时间至多一个 Run。
_Avoid_: Turn（指整段运行时）, Task, Job

**Step**:
Run 里的一个单元：模型思考一次，随后执行它要求的工具调用。
_Avoid_: Tick, Iteration, Round

**Input**:
交给对话的一样东西，会触发一次 Run：一条消息、一个工具的结果、一个 Child 的汇报、一次定时触发。
_Avoid_: Message（泛指时）, Request, Command, Trigger

### 与人交互

**Steer**:
Run 进行中送达的补充指示，在当前这批工具调用结束后、模型下一步思考之前生效。
_Avoid_: Interrupt（指补充指示时）, Inject, Nudge

**Follow-up**:
Run 结束后才开始处理的下一条输入。Run 进行中提交的消息默认是它。
_Avoid_: Queued message, Pending input

**Attention**:
对话无法自行继续、必须由人来决定的事项：一次审批或一个问题。一个对话同一时间只问一件事。
_Avoid_: Ask, Question, Approval（作为统称时）, Prompt

**Answer**:
人对一个 Attention 的回应：批准、拒绝或一段文字。
_Avoid_: Response, Verdict, Decision（指人的回应时）

### 脑与手

**Brain**:
运行时的持久部分：拥有状态、上下文和编排决策。
_Avoid_: Harness, Orchestrator, Core

**Hand**:
一次性的执行环境，运行不可信的工作：shell、文件、浏览器。可以随时销毁而不影响 Brain。
_Avoid_: Sandbox, Executor, Worker, Tool runner

**Hand tool**:
效果落在某个 Hand 里的工具，例如执行命令、读写文件。Hand tool 的失败是给模型看的结果，不终止 Run。
_Avoid_: External tool, Action tool

**Brain tool**:
只触碰对话自身状态、从不经过 Hand 的工具，例如派生 Child、请求压缩。
_Avoid_: Internal tool, Control tool

### 上下文管理

**Checkpoint**:
转录里的一条条目，概括它之前的内容；模型看到的是最近一个 Checkpoint 加上它之后的条目。
_Avoid_: Summary（指条目时）, Compaction entry, Memory

**Retention**:
对话的转录在归档里保留多久。默认永久保留。
_Avoid_: TTL, Expiry, Cleanup period

**Compaction**:
Agent 主动发起的动作：把较早的内容概括成一个 Checkpoint，并决定此后自己保留哪些内容。它只改变 Agent 看到什么，不改变转录。
_Avoid_: Summarization, Truncation, Context edit, 自动压缩

**Handoff**:
一种特殊的 Checkpoint：Agent 判断一件事告一段落时，为下一次接手写的交接说明。
_Avoid_: Handover, Handoff note, 交接文档（作为内部术语时）

### 多 agent

**Child**:
由另一个对话派生的对话；派生它的对话是它的 Parent。一个对话的 Parent 至多一个。一个对话要并行做的每件事各是一个 Child。
_Avoid_: Subagent, Spawn, Worker, Ticket, Work item

**Parent**:
派生了某个 Child 的对话。Parent 等待 Child 的汇报，汇报是一种 Input。
_Avoid_: Owner, Supervisor, Orchestrator

**Hypervisor**:
一个被授权使用编排原语去派生、联系和停止其他 Agent 的 Agent。怎么编排由它自己决定，运行时不替它决定。
_Avoid_: Orchestrator, Router, Manager, Supervisor

**Orchestration primitive**:
Hypervisor 可用的少数几个动作：派生、联系、停止、查看。
_Avoid_: Management tool

### 扩展与规则

**Plugin**:
可安装的一组扩展：工具、提示段落、钩子和压缩策略。对话按名字引用它。
_Avoid_: Extension, Addon, Module

**Verdict**:
对一个动作能否执行的裁定：自动执行、先问人、拒绝。规则由最具体的一条决定，Plugin 只能收紧，不能放松。
_Avoid_: Permission, Decision, Policy
