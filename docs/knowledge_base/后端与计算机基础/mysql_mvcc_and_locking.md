# MySQL InnoDB 事务、MVCC 与锁机制核心要点

## 1. MVCC 多版本并发控制

InnoDB 在 `READ COMMITTED`（RC）和 `REPEATABLE READ`（RR）隔离级别下，通过 **Undo Log 版本链 + ReadView** 实现非锁定一致性读：
- 每行记录包含隐藏列 `DB_TRX_ID`（最近修改事务 ID）与 `DB_ROLL_PTR`（指向 Undo Log 旧版本的回滚指针）；
- **RC 与 RR 的本质区别**：RC 在每条 `SELECT` 语句执行前生成新的 ReadView；RR 仅在事务首次执行普通 `SELECT` 时生成一次 ReadView 并复用至事务结束。

## 2. 幻读与临键锁（Next-Key Lock）

在 RR 隔离级别下：
- **快照读**依靠 MVCC 复用同一 ReadView，避免绝大多数幻读；
- **当前读**（如 `SELECT ... FOR UPDATE`、`UPDATE`、`DELETE`）通过 **Next-Key Lock（记录锁 + 间隙锁）** 锁住扫描到的索引区间，防止其他事务在间隙内插入新记录。

## 3. 日志协作与崩溃恢复

InnoDB 依赖两类核心日志保证 ACID：
- **Redo Log（物理页修改日志）**：采用 WAL（Write-Ahead Logging）机制，先写日志再异步刷脏页，保证事务持久性（Durability）；
- **Binlog（逻辑归档日志）**：Server 层记录，用于主从复制与按时间点恢复；通过 **两阶段提交（2PC）** 保持 Redo Log 与 Binlog 逻辑一致。
