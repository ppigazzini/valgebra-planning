---
description: Every work the method and the modules cite, under its key.
---

# References

The works the method and the modules cite, each under the key a text cites it by: the
surnames of its one or two authors, or its first author's with `et al.`, and the year. A work
read in a preprint names the version read, an arXiv link its version, and a place cited in it,
a section or a numbered statement, is that version's.
`tools/docs_lint.py` holds this list and the citations in the tree equal, in both
directions.

## Planning under nondeterminism

- **Cimatti et al. 2003.** A. Cimatti, M. Pistore, M. Roveri, P. Traverso. Weak, strong,
  and strong cyclic planning via symbolic model checking. Artificial Intelligence 147,
  2003, 35-84. [doi:10.1016/S0004-3702(02)00374-0](https://doi.org/10.1016/S0004-3702(02)00374-0)
- **Bertoli et al. 2006.** P. Bertoli, A. Cimatti, M. Roveri, P. Traverso. Strong planning
  under partial observability. Artificial Intelligence 170, 2006, 337-384.
  [doi:10.1016/j.artint.2006.01.004](https://doi.org/10.1016/j.artint.2006.01.004)
- **Bonet and Geffner 2011.** B. Bonet, H. Geffner. Planning under partial observability by
  classical replanning: theory and experiments. IJCAI 2011, 1936-1941. What a path knows stays
  known in every belief it reaches later (Prop. 3), over actions with one outcome.
- **Muise et al. 2014.** C. Muise, V. Belle, S. A. McIlraith. Computing contingent plans via
  fully observable non-deterministic planning. AAAI 2014, 2322-2329. A sensing action applies only
  where what it senses is not known (Def. 2).
- **Daniele et al. 2000.** M. Daniele, P. Traverso, M. Y. Vardi. Strong cyclic planning
  revisited. European Conference on Planning (ECP 1999), Springer, 2000.
- **De Giacomo et al. 2025.** G. De Giacomo, G. Parretti, S. Zhu. LTLf adaptive synthesis for
  multi-tier goals in nondeterministic domains. ICAPS 2025.
  [doi:10.1609/icaps.v35i1.36135](https://doi.org/10.1609/icaps.v35i1.36135), read in
  [arXiv:2504.20983v1](https://arxiv.org/abs/2504.20983v1). An adaptive strategy wins the best of
  its goals it can be sure of, and keeps a better one open only where that stays won (Def. 4).
- **Aineto and Scala 2025.** D. Aineto, E. Scala. Cost-optimal FOND planning as bi-objective
  best-first search. ICAPS 2025.
  [doi:10.1609/icaps.v35i1.36110](https://doi.org/10.1609/icaps.v35i1.36110). A policy's worst case
  is the cost of its dearest run (Def. 6).
- **Canonaco et al. 2026.** G. Canonaco, A. Pozanco, D. Borrajo. Cost-sensitive reversibility of
  non-deterministic actions. [arXiv:2611.30399v1](https://arxiv.org/abs/2611.30399v1), 2026. A
  lower bound no higher than any path's cost rejects what no path does within a budget (§5.4).
- **Aminof et al. 2026.** B. Aminof, T. K. Nguyen, S. Rubin. FONDANT: strong and best-effort
  planning via antichains. [arXiv:2609.35160v1](https://arxiv.org/abs/2609.35160v1), 2026. A
  policy dominates another where it reaches the goal in every environment the other does, and a
  best-effort policy, which no other strictly dominates, follows a strong policy where one
  exists, else a weak one (§2.2).
- **Messa and Pereira 2026.** F. Messa, A. G. Pereira. Planning with uncertainty: symmetries, policy
  inference, and solution compression. Artificial Intelligence 358, 2026, 104574.
  [doi:10.1016/j.artint.2026.104574](https://doi.org/10.1016/j.artint.2026.104574), read in
  [arXiv:2403.19883v2](https://arxiv.org/abs/2403.19883v2). A structural symmetry permutes facts and
  actions and keeps the goal, so what follows a state's image is the image of what follows the state
  (§5.1).

## Abstraction over Boolean algebras

- **Graf and Saidi 1997.** S. Graf, H. Saidi. Construction of abstract state graphs with
  PVS. CAV 1997. An abstract state graph verifies a property "without existential
  quantification over paths" (§1), so a return counts toward a weak program only where a value
  is proven to reach it.
- **D'Antoni and Veanes 2017.** L. D'Antoni, M. Veanes. The power of symbolic automata and
  transducers. CAV 2017.
- **Ball et al. 2001.** T. Ball, R. Majumdar, T. Millstein, S. K. Rajamani. Automatic predicate
  abstraction of C programs. PLDI 2001.
- **Godefroid 2014.** P. Godefroid. May/must abstraction-based software model checking for
  sound verification and falsification. Software Systems Safety, NATO Science for Peace and
  Security Series D 36, IOS Press, 2014, 1-16.
  [doi:10.3233/978-1-61499-385-8-1](https://doi.org/10.3233/978-1-61499-385-8-1), read in the
  copy Microsoft Research publishes. An abstraction holding more states than the system proves
  what holds on every path and refutes nothing (§7), nor establishes an existential property,
  as that a weak program's return is reached; one with must-transitions refutes too, its
  definite answers the system's (Def. 15, Thm. 4).
- **Clarke et al. 2000.** E. Clarke, O. Grumberg, S. Jha, Y. Lu, H. Veith.
  Counterexample-guided abstraction refinement. CAV 2000, LNCS 1855, 154-169. A counterexample
  found on an abstraction is reported only once it is shown to correspond to a path of the
  concrete system (§4.2), as a witness of a belief holding more values than any run is reported
  only on a value of the belief made and checked by membership, or one valgebra proves it holds.

- **Kupferman and Vardi 1999.** O. Kupferman, M. Y. Vardi. Vacuity detection in temporal model
  checking. CHARME 1999, LNCS 1703, 82-98.
  [doi:10.1007/3-540-48153-2_8](https://doi.org/10.1007/3-540-48153-2_8). The extended version
  is in International Journal on Software Tools for Technology Transfer 4(2), 2003, 224-233,
  [doi:10.1007/s100090100062](https://doi.org/10.1007/s100090100062), whose numbering is not
  the one cited here.
- **Bauer et al. 2011.** A. Bauer, M. Leucker, C. Schallhart. Runtime verification for LTL and
  TLTL. ACM Transactions on Software Engineering and Methodology 20(4), 2011.
  [doi:10.1145/2000799.2000800](https://doi.org/10.1145/2000799.2000800), read in the authors'
  manuscript. A monitor decides a property on a prefix only by a bad or a good one, which a
  pending state is not.
- **Hublet et al. 2026.** F. Hublet, D. Basin, S. Krstić. Practical runtime enforcement of
  first-order temporal requirements. [arXiv:2610.04611v1](https://arxiv.org/abs/2610.04611v1), 2026.
  An enforcer suppresses the events of a fixed set and observes the others (§2.3): a person's stop.
- **Roşu and Chen 2012.** G. Roşu, F. Chen. Semantics and algorithms for parametric monitoring.
  Logical Methods in Computer Science 8(1:09), 2012. Parametric trace slicing: the instances a
  run and a proxy hold, and those the walk holds of each value.
- **Fink et al. 2008.** S. J. Fink, E. Yahav, N. Dor, G. Ramalingam, E. Geay. Effective typestate
  verification in the presence of aliasing. ACM Transactions on Software Engineering and
  Methodology 17(2), 2008, read in the authors' copy. A strong update needs one concrete object,
  and a focus splits a summary by the object an operation reads.
- **Naeem and Lhoták 2008.** N. A. Naeem, O. Lhoták. Typestate-like analysis of multiple
  interacting objects. OOPSLA 2008, 347-366.
  [doi:10.1145/1449764.1449792](https://doi.org/10.1145/1449764.1449792). An object read as the
  set of names holding it, which tells may and must alias apart at once.
- **Balakrishnan and Reps 2006.** G. Balakrishnan, T. Reps. Recency-abstraction for
  heap-allocated storage. SAS 2006, LNCS 4134, 221-239.
  [doi:10.1007/11823230_15](https://doi.org/10.1007/11823230_15), read in the authors' copy. The
  object made last is one, and those made before it a summary.

- **Uppar et al. 2026.** A. Uppar, O. Muhammad, S. Prabhu S, D. D'Souza, P. Madhusudan,
  A. Murali. Verification modulo tested library contracts.
  [arXiv:2604.15533v2](https://arxiv.org/abs/2604.15533v2), 2026. A client is proven correct
  assuming its library's contracts, and the library passes testing against them in place of a
  proof (§1).
- **Jhala and Vazou 2020.** R. Jhala, N. Vazou. Refinement types: a tutorial.
  [arXiv:2010.07763v1](https://arxiv.org/abs/2010.07763v1), 2020. A function's output type may name
  its input, so the set of a result turns on the call's argument (§3.3.2).

## Records and their fields

- **Frisch et al. 2008.** A. Frisch, G. Castagna, V. Benzaken. Semantic subtyping: dealing
  set-theoretically with function, union, intersection, and negation types. Journal of the ACM
  55(4), 2008, article 19. [doi:10.1145/1391289.1391293](https://doi.org/10.1145/1391289.1391293).
  A type lies below another exactly where the first less the second is empty (§4.1).
- **Castagna and Frisch 2005.** G. Castagna, A. Frisch. A gentle introduction to semantic
  subtyping. PPDP 2005, a joint ICALP/PPDP keynote, read in the authors' copy. A type is a set of
  values and one type is a subtype of another exactly where its set lies inside the other's.
- **Castagna 2023.** G. Castagna. Typing records, maps, and structs. Proc. ACM Program. Lang.
  7 (ICFP), 2023, article 196. [doi:10.1145/3607838](https://doi.org/10.1145/3607838).
  Selection of a field the record's type proves defined, and the projection that types it;
  open and closed record types.
- **Castagna et al. 2022.** G. Castagna, M. Laurent, K. Nguyễn, M. Lutze. On type-cases, union
  elimination, and occurrence typing. Proc. ACM Program. Lang. 6 (POPL), 2022, article 13.
  [doi:10.1145/3498674](https://doi.org/10.1145/3498674). A test that a value is of a type refines
  the value in each branch: of the type in one, of the rest of its annotation in the other.
- **Castagna and Duboc 2024.** G. Castagna, G. Duboc. Guard analysis and safe erasure gradual
  typing: a type system for Elixir. [arXiv:2408.14345v6](https://arxiv.org/abs/2408.14345v6),
  2024. A guard compiled to a type test, a negated guard to the test of its negation (Fig.
  23, Fig. 24), and the narrowing a test gives each side of a branch.
- **Attouche et al. 2022.** L. Attouche, M.-A. Baazizi, D. Colazzo, G. Ghelli, C. Sartiani,
  S. Scherzinger. Witness generation for JSON Schema. PVLDB 15(13), 2022.
  [doi:10.14778/3565838.3565852](https://doi.org/10.14778/3565838.3565852). Inclusion decided by a
  witness (§1): the value a refuted link shows.
- **Attouche et al. 2024.** L. Attouche, M.-A. Baazizi, D. Colazzo, G. Ghelli, C. Sartiani,
  S. Scherzinger. Validation of modern JSON Schema: formalization and complexity. Proc. ACM
  Program. Lang. 8 (POPL), 2024, article 49.
  [doi:10.1145/3632891](https://doi.org/10.1145/3632891). Which keys
  `additionalProperties` and `unevaluatedProperties` read: a result read closed.
- **Baazizi et al. 2027.** M.-A. Baazizi, D. Colazzo, G. Ghelli, C. Sartiani, S. Scherzinger.
  Classical and modern JSON Schema: a tutorial. ACM Comput. Surv. 59, 2, 2027, article 48.
  [doi:10.1145/3859866](https://doi.org/10.1145/3859866). What a draft up to 7 ignores and a later
  one asserts: the keywords beside a `$ref`, and an `additionalItems` beside no array of `items`.

## Synthesis from typed components

- **Feng et al. 2017.** Y. Feng, R. Martins, Y. Wang, I. Dillig, T. W. Reps.
  Component-based synthesis for complex APIs. POPL 2017. The reachability pruning of
  SyPet, whose programs use each input at least once.
- **Guo et al. 2022.** Z. Guo, D. Cao, D. Tjong, J. Yang, C. Schlesinger, N. Polikarpova.
  Type-directed program synthesis for RESTful APIs. PLDI 2022.
  [doi:10.1145/3519939.3523450](https://doi.org/10.1145/3519939.3523450), read in
  [arXiv:2203.16697v2](https://arxiv.org/abs/2203.16697v2). Semantic types mined from observed
  calls, as APIphany.
- **Polikarpova et al. 2016.** N. Polikarpova, I. Kuraj, A. Solar-Lezama. Program synthesis
  from polymorphic refinement types. PLDI 2016.
  [arXiv:1510.08419v3](https://arxiv.org/abs/1510.08419v3). Synquid, which abduces the
  condition a branch tests from the predicates a user names.

## Language models as planners and agents

- **Kambhampati et al. 2024.** S. Kambhampati, K. Valmeekam, L. Guan, M. Verma, K. Stechly,
  S. Bhambri, L. Saldyt, A. Murthy. Position: LLMs can't plan, but can help planning in
  LLM-Modulo frameworks. ICML 2024, PMLR 235.
  [arXiv:2402.01817v3](https://arxiv.org/abs/2402.01817v3)
- **Yao et al. 2024.** S. Yao, N. Shinn, P. Razavi, K. Narasimhan. τ-bench: a benchmark for
  tool-agent-user interaction in real-world domains.
  [arXiv:2406.12045v1](https://arxiv.org/abs/2406.12045v1), 2024.
- **Elkoussy and Perez 2026.** L. Elkoussy, J. Perez. AgentLTL: a trace-verification
  framework for measuring, enforcing, and training procedural compliance in tool-using LLM
  agents. [arXiv:2607.02599v1](https://arxiv.org/abs/2607.02599v1), 2026.
- **Kamath et al. 2025.** A. Kamath, S. Zhang, C. Xu, S. Ugare, G. Singh, S. Misailovic.
  Enforcing temporal constraints for LLM agents.
  [arXiv:2512.23738v1](https://arxiv.org/abs/2512.23738v1), 2025. Agent-C, whose rules bind an
  argument's value across two calls, as a policy with `per` does.
- **Liu et al. 2026.** Y. Liu, Y. Liu, Q. Lu. RetryBench: evaluating retry decisions and
  idempotent recovery of LLM agents after tool-call timeouts.
  [arXiv:2610.15884v4](https://arxiv.org/abs/2610.15884v4), 2026.
- **Mansoor et al. 2026.** I. K. Mansoor, A. Phadke, P. Rana. Verified tool calls improve LLM
  agent reliability under non-atomic failures.
  [arXiv:2608.02645v1](https://arxiv.org/abs/2608.02645v1), 2026. A postcondition read before a
  retry, which the method does not read.

## Information flow and privilege for agents

- **Sah et al. 2026.** T. Sah, V. Srivastava, D. Sah, K. Jordan. The verifier tax: horizon
  dependent safety success tradeoffs in tool using LLM agents. ACM CAIS 2026.
  [arXiv:2603.19328v1](https://arxiv.org/abs/2603.19328v1). Integrity leaks, identifiers made up
  to pass authentication, and deterministic grounding gates against them: a flow rule with
  `only` over a program, and the proxy's check at run time.
- **Lilienthal and Hong 2025.** D. Lilienthal, S. Hong. Mind the gap: time-of-check to
  time-of-use vulnerabilities in LLM-enabled agents.
  [arXiv:2508.17155v1](https://arxiv.org/abs/2508.17155v1), 2025. An agent assumes its
  environment unchanged between two of its calls, and another process may change it (§3.1).
- **Beurer-Kellner et al. 2025.** L. Beurer-Kellner, B. Buesser, A.-M. Creţu, E. Debenedetti,
  D. Dobos, D. Fabian, M. Fischer, D. Froelicher, K. Grosse, D. Naeff, E. Ozoani, A. Paverd,
  F. Tramèr, V. Volhejn. Design patterns for securing LLM agents against prompt injections.
  [arXiv:2506.08837](https://arxiv.org/abs/2506.08837), 2025. Plan-then-execute and
  code-then-execute, the order the critic and the runner hold.
- **Nasr et al. 2025.** M. Nasr, N. Carlini, C. Sitawarin, S. V. Schulhoff, J. Hayes, M. Ilie,
  J. Pluto, S. Song, H. Chaudhari, I. Shumailov, A. Thakurta, K. Y. Xiao, A. Terzis,
  F. Tramèr. The attacker moves second: stronger adaptive attacks bypass defenses against LLM
  jailbreaks and prompt injections. [arXiv:2510.09023](https://arxiv.org/abs/2510.09023), 2025.
  Why the proxy's flow rules, read by equality, are no guarantee.
- **Debenedetti et al. 2025.** E. Debenedetti, I. Shumailov, T. Fan, J. Hayes, N. Carlini,
  D. Fabian, C. Kern, C. Shi, A. Terzis, F. Tramèr. Defeating prompt injections by design.
  [arXiv:2503.18813v2](https://arxiv.org/abs/2503.18813v2), 2025. CaMeL.
- **Costa et al. 2025.** M. Costa, B. Köpf, A. Kolluri, A. Paverd, M. Russinovich,
  A. Salem, S. Tople, L. Wutschitz, S. Zanella-Béguelin. Securing AI agents with
  information-flow control. [arXiv:2505.23643v2](https://arxiv.org/abs/2505.23643v2), 2025.
  FIDES.
- **Gregory et al. 2026.** J. Gregory, K. Domico, K. Li, J.-C. Noirot Ferrand, P. McDaniel. The
  limits of information-flow control enforcement for agentic systems.
  [arXiv:2611.10395v1](https://arxiv.org/abs/2611.10395v1), 2026. Label creep, which a rule's
  `cleanedBy` ends.
- **Bloom 1970.** B. H. Bloom. Space/time trade-offs in hash coding with allowable errors.
  Communications of the ACM 13(7), 422–426, 1970.
  [doi:10.1145/362686.362692](https://doi.org/10.1145/362686.362692). What a proxy marks the
  values it drops in.
- **Shi et al. 2025.** T. Shi, J. He, Z. Wang, H. Li, L. Wu, W. Guo, D. Song. Progent:
  securing AI agents with privilege control.
  [arXiv:2504.11703v3](https://arxiv.org/abs/2504.11703v3), 2025. The paper writes a rule as an
  object, its priority, effect, conditions and fallback named (Fig. 9); its code,
  [sunblaze-ucb/progent](https://github.com/sunblaze-ucb/progent) (MIT), writes one as the list
  `(priority, effect, condition, fallback)`, effect 0 allowing and 1 forbidding, fallback 0
  returning a message, 1 ending the run and 2 asking the user, the form this package reads.
- **Lian et al. 2026.** Z. Lian, C.-I. Fan, T. Morikawa, M.-F. Tsai, C. Su. From denial to detour:
  how recovery hints enable authorization bypass in LLM agents.
  [arXiv:2611.37500v3](https://arxiv.org/abs/2611.37500v3), 2026. Why a policy's refusal names a
  call only where it leads to the refused one.
- **Zhou 2026.** D. Zhou. The refusal loop: when enforcement undermines authorization in LLM agents.
  [arXiv:2612.01151v1](https://arxiv.org/abs/2612.01151v1), 2026. Why a refusal under a policy or a
  flow rule names no value the rule admits (§4.2).
- **Ray and Goyal 2026.** J. Ray, A. Goyal. Structured feedback improves repair in an LLM agent
  loop. [arXiv:2607.14167v1](https://arxiv.org/abs/2607.14167v1), 2026. Why the critic answers a
  line it refuses with what to write in its place, and a policy left undecided with the values it
  turns on.
- **Sikaroudi 2026.** M. Sikaroudi. Concordat: typed sessions for LLM agents.
  [arXiv:2610.37461v2](https://arxiv.org/abs/2610.37461v2), 2026. A protocol every state of which
  is reached and reaches an end, as the check of a library asks of a policy.
- **Shaikh and Montaruli 2026.** F. Shaikh, B. Montaruli. MCP tool poisoning in agentic AI
  frameworks: a cross-framework measurement study. AISec 2026.
  [arXiv:2611.03555v2](https://arxiv.org/abs/2611.03555v2), 2026. Why a proxy given a library
  lists the library's copy of each tool, words and schemas, and names where the server's differs.
- **Tan et al. 2026.** H. Tan, Y. Wang, P. Zhang, S. Li, J. Shen. Etas: an effect-typed language
  for agent systems. [arXiv:2607.17780v2](https://arxiv.org/abs/2607.17780v2), 2026. The words of
  calls out at once are the shuffle of each one's, over which a policy's states are found exactly.
- **Xiao 2026.** X. Xiao. When the gate fails: failure semantics and the limits of pre-tool
  mediation in AI agents. [arXiv:2612.16477v1](https://arxiv.org/abs/2612.16477v1), 2026. Why a
  fault of the proxy's own check blocks.

## Specifications and prior work

- [Model Context Protocol, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28):
  a tool's `inputSchema`, `outputSchema` and annotations, and a result's `isError`.
- [The Python Language Reference, 3.15](https://docs.python.org/3.15/reference/lexical_analysis.html):
  §2.3.4, a name is read in its NFKC form, so two spellings may name one value, the reader's
  comparison of a task's inputs with the names a program calls, and `read_task`'s refusal of an
  input Python reads as another name; §3.2.4.1, §6.10.1 and §6.10.2,
  `True` equal to `1` and `False` to `0`, which the reader refuses a test on where JSON's
  equality parts from it; §8.3, a loop's names stay bound past their iteration, which the reader
  refuses a loop reading; §8.4.1, an `except` clause tests an error against the class its
  expression evaluates to, and clears the name it binds the error to at the clause's end, where
  the reader refuses a handler Python reads otherwise; §2.1.2, a line ends at LF, CR LF or CR, each read as LF even inside a
  string literal, where a stub's docstring breaks a description's lines; §2.5.6, a raw literal
  holds each backslash as written, as a stub's docstring does.
- [The Python Standard Library, 3.15](https://docs.python.org/3.15/library/functions.html#compile):
  Built-in Functions, the five classes `compile` raises on a text, each of which the reader
  refuses as a `ProgramError`; Built-in Constants, `__debug__` a constant no assignment names,
  which no program spells as a name.
- [PEP 257, Docstring Conventions](https://peps.python.org/pep-0257/): a docstring holding a
  backslash is written raw, as each stub's is.
- [JSON Schema draft 2020-12](https://json-schema.org/draft/2020-12), read by
  [valgebra-jsonschema](https://github.com/ppigazzini/valgebra-jsonschema).
