# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Migrating from 0.6

Data from 0.6 migrates on its own; an app, and its settings, may need the
changes listed below. Each item ends with its full entry: the section, then
the start of the entry's title.

#### What happens on its own

- Each knowledge base folder is imported into one `kb.sqlite` at its first
  open, and every document is embedded again at the first open that has the
  model; the old files move to `pre-0.7.0/` (going back to 0.6 means restoring
  them by hand), and `embeddings/` is deleted. (Changed: **The knowledge base
  keeps…**)
- 0.6's `memories.json` is imported once into the user scope: the model's
  memories as memories, the extracted ones as proposals in `/memory inbox`
  (past its 100, only in `memory/pre-0.7.0/`), the archived ones not at all.
  (Changed: **Memories are markdown files…**)
- A saved grant on `/`, home or above it, or whose literal part holds a
  wildcard, is dropped at startup with a warning. (Security: **A grant for a
  file…**, **An approval is remembered…**)

#### What an app must change

- `BaseCLIApp` now defines `main`, `add_arguments`, `from_args`,
  `session_start` and `exit_status`: rename an app's own attributes of those
  names. (Added: **`BaseCLIApp.main()`…**)
- thinking-prompt 0.4: drop `AppInfo(echo_thinking=)`; define
  `get_theme(name)` for `get_styles()` (`get_default_styles()` is gone); catch
  `asyncio.CancelledError` from `MessageProcessor.process()` and
  `process_resume()`; pass `description=` and `max_width=` to
  `field_to_ui_item`. (Changed: **agentic-cli runs on thinking-prompt…**)
- `SettingsPersistence(app_name)` needs the app's name, `save(settings,
  keys=...)` the fields to write; `load()` and the `path=` dump are gone. A
  `save_settings` override takes `keys`, or `/settings` reports "Settings
  applied but not saved". (Removed: **`SettingsPersistence.save()`…**)
- A `get_ui_setting_keys()` override extends `super()`'s list, or `/settings`
  shows only the pickers it names. (Changed: **`/settings` has a model
  picker…**)
- `MemoryItem` is `Memory`; `MemoryStore(user_dir, project_dir=None, ...)`
  replaces `MemoryStore(base_dir, embedding_service=)` and
  `memory_tools.MemoryStore(settings)`; `on_session_end` returns
  `list[Proposal]`. (Removed: **The 0.6 memory store…**,
  **`agentic_cli.tools.memory_tools.MemoryStore(settings)`**)
- `save_memory(description, content, type, scope="project",
  user_requested=False)` replaces `save_memory(content, tags, importance)`,
  and no memory tool takes `tags`, `importance`, `include_archived` or
  `purge`. (Removed: **The 0.6 memory store…**)
- The knowledge base is `agentic_cli.memory.kb`; `agentic_cli.knowledge_base`,
  `tools.kb_convert` and the FAISS and BM25 classes are gone.
  `KnowledgeBaseManager(base_dir)` reads no settings: pass `embedding=` (under
  another model a knowledge base re-embeds all its text) and `summarizer=`.
  `list_documents` returns no text or chunks. (Removed:
  **`agentic_cli.knowledge_base`**; Changed: **The knowledge base keeps…**)
- A tool declares `requires="knowledge_base"`; `workflow.kb_manager` and
  `user_kb_manager` are `workflow.knowledge_base`, and
  `workflow.memory_manager` is `workflow.memory_store`, built by
  `memory_services.open_knowledge_base` and `open_memory_store`; the factories
  take a `KnowledgeBase`. (Removed: **`requires="kb_manager"`** and the four
  entries after it, to **`memory_services.build_memory_store`**)
- `kb_ingest_url` is gone: `web_fetch` the page, then `kb_ingest_file` its
  `saved_path`. (Removed: **The `kb_ingest_url` tool**)
- A `filesystem.*`, `http.*` or `shell.*` capability needs `target_arg=` or
  `target=`, and `task` is a reserved tool name. (Changed: **A resource
  capability…**; Added: **`task` is a reserved…**)
- In an ADK app built from configs, a sub-agent is called through `task` and
  returns (no `transfer_to_agent`), seeing only its task unless
  `inherit_context=True`, and shares only the outside-content mark with its
  caller (its plan and tasks are its own): any other session-state key an ADK
  tool writes in a sub-agent run, `user:` and `app:` keys too, never
  reaches the conversation; a synchronous tool must be safe in a worker
  thread beside other calls; a prompt's `{name}` is not filled from session
  state.
  (Changed: **ADK sub-agents are delegated…**, **One `task` tool on both
  backends…**, **On ADK, synchronous…**, **On ADK, an agent's prompt…**)
- On both backends a coordinator delegates with `task(agent_type=, title=,
  objective=, ...)` and reads the run's envelope, a JSON object, as the
  call's result: a prompt that names a sub-agent's own tool
  (`researcher(request=...)`) or Deep Agents' `description` and
  `subagent_type` should name `task` and the brief's fields, and code that
  read a delegation's `TOOL_RESULT` as text reads `metadata["result"]["result"]`.
  (Changed: **One `task` tool on both backends…**, **A delegation's result
  is the run's envelope…**)
- A native ADK YAML app (`adk_config_path`) needs an `LlmAgent` root, agent
  names unique across its tree and no task-mode agent; agent configs passed
  with it are ignored, so name its tools in the YAML; a YAML ADK cannot load
  raises `AgentGraphError`. (Changed: **A native ADK YAML app runs as…**)
- `app_name` comes only from the settings class or the constructor; ADK 2
  refuses one that does not start with a letter, holds other than letters,
  digits, `_` and `-`, or is `user`. Code calling ADK follows ADK 2's notes.
  (Changed: **`app_name` comes only…**, **agentic-cli runs on ADK 2**)
- A settings class built from the mixins must list them before
  pydantic-settings' `BaseSettings`, and a skill path or `skills_dirs` entry
  must be absolute. (Security: **A settings class composed…**, **A skill name
  is looked up…**)
- `ModelRegistry`, `manager.model_registry`, the settings' model helpers and
  the backends' private model code give way to `manager.catalog`,
  `agentic_cli.models` and the model factories; `manager.model` is a
  `provider:model` reference. (Removed: **`agentic_cli.workflow.models`**,
  both **Settings helpers**; Changed: **`manager.model` is…**)
- `list_sessions` returns `SessionInfo` rows (`session_id`, `updated`,
  `turns`); an app's own session backend implements `session_info`. (Changed:
  **`list_sessions` returns…**)
- `search_arxiv` and `URLValidator.resolve_and_validate` are coroutines;
  `load_agents_from_yaml` raises `ValueError` for a file it cannot use.
  (Fixed: **arXiv requests are paced…**, **`load_agents_from_yaml` raises…**;
  Changed: **`web_fetch` answers an error…**)
- A custom `JobBackend` whose queued jobs a later start can launch from the
  saved spec (plain data: a command, a remote request) sets
  `survives_restart = True`; with the default, False, a queued job runs only
  in the app that submitted it, and is failed if that app closes before
  starting it. (Fixed: **A queued in-process job runs…**)
- On ADK, `process()` and `resume_with_job_result()` yield a failed turn's
  one `ERROR` (not recoverable; `rate_limited`, `error_type`) and return,
  where they raised: read the event instead of catching the exception.
  (Changed: **A failed ADK turn yields…**)
- Gone: `agentic_cli.tools.shell` (the OS sandbox is
  `agentic_cli.tools.os_sandbox`), `ExecutionTimeoutError`,
  `WorkflowEvent.tool_result(duration_ms=)`, `UsageTracker.record()`'s
  `context_trimmed_already`, `PaperResult`, `WebResult`, `google_search_tool`
  and unused members such as `ToolRegistry.get_functions`. (Removed: **The
  shell toolset…**, **`WorkflowEvent.tool_result(duration_ms=)`…**, **The
  token-drop warning**, **`agentic_cli.tools.search_sources.PaperResult`**,
  **`agentic_cli.tools.google_search_tool`**, **Public members nothing…**)

#### Behaviour a user will notice

- `execute_python` runs inside the OS sandbox or is refused
  (`os_sandbox_strict` now defaults to true): on Windows, or Linux without a
  usable bubblewrap, until `os_sandbox_enabled` is false, and then each call
  asks. (Security: **`execute_python` runs…**)
- On the `local` `sandbox_execute` backend (opt-in:
  `stateful_executor_backend` is `none` by default) every call asks, no import
  is blocked, and `!pip` installs into the app's own environment. (Security:
  **`execute_python` runs…**; Changed: **The local `sandbox_execute`…**)
- Once a conversation has run a tool that brings outside content, every memory
  write in it asks; on ADK a conversation from before 0.7.0 counts as such.
  (Security: **A web page can no longer…**)
- Reading the credential stores, the app's keys and settings or the project's
  `.env` files, and writing its `.git`, are denied whatever the rules and
  grants say. (Security: **The default permission rules…**)
- A project knowledge base that is a symlink, or one with a symlinked
  subfolder, no longer opens, and staging a sandbox input from inside a
  session's folder fails. (Security: **The knowledge base never follows…**,
  **The sandbox's file transfer…**)
- `edit_file` refuses text found more than once unless `replace_all=True`; a
  tool result over `tool_result_max_chars` (50,000) is cut, its full output
  saved. (Changed: **`edit_file` changes one place…**; Added: **A tool result
  too big…**)
- On ADK the main agent's conversation is summarized as it grows, and Claude
  and Gemini prompts are cached (`prompt_caching_enabled`, on by default).
  (Added: **ADK summarizes…**; Changed: **The ADK backend caches…**)
- With a Google key, no `models` list and no listing yet, an agent without a
  model runs on `gemini-3.8-flash`, where 0.6 ran on `gemini-2.5-flash`.
  (Changed: **Models are named…**)
- A model its provider's listing lacks no longer stops the start, where 0.6
  refused it: the workflow runs on it as the settings name it, one warning
  names the setting and what to do, and a turn on it fails at the provider. A
  start waits on a listing only to fill a gap the settings leave. (Changed:
  **A model the settings name is used…**, **Startup no longer lists…**)
- `/settings` (Save or Cancel, no Ctrl+S) writes a pick equal to the default
  too, and no save removes a key (delete it from `~/.{app_name}/settings.json`
  to follow the app again); its pickers offer the `models` list. (Fixed: **A
  pick of the class default…**; Changed: **`/settings` has a model picker…**)
- `/resume` reopens a conversation and `/jobs resume` resumes finished jobs;
  `/help` groups the commands; `/memory` reviews memories and the proposals a
  conversation's end now files; `/compact` and `/new` are new. (Changed:
  **`/resume` reopens…**, **`/help` lists…**; Added: **`/memory`, to
  review…**, **`/compact [focus]`…**)
- On ADK a failed turn is shown as `<the error> [<its type>]`, as on Deep
  Agents, where it was `Workflow error: <the error>`; a rate limit is said
  as before. (Changed: **A failed ADK turn yields…**)
- On ADK `TASK_PROGRESS` comes only when a tool call changed the task list,
  and a list whose tasks are all done stays: `get_tasks` answers it, where
  0.6 cleared it. (Changed: **On ADK, task progress is reported…**)
- A sub-agent run past 100 model calls ends with a partial answer, more than
  4 parallel delegations queue, and a turn starts at most 20 sub-agent runs;
  an app sets other numbers with `subagents=SubAgentPolicy(...)`. (Added:
  **`SubAgentPolicy` and `AgentLimits`…**)

#### Settings that moved or changed meaning

- `model_providers` (user-only) defines every provider but Google, Anthropic
  and OpenAI; `models` is the list the pickers offer; `model_roles` maps
  `fast`, `strong` and an app's roles; `default_model` is never a role.
  (Added: **Model settings**; Changed: **`settings.set_model()`…**)
- `budget` thinking on a model that takes levels (Gemini 3, Claude 4.6 and
  later) fails at startup; an agent's bare `model` that is no model id is an
  app role, run on the default model with a warning, where 0.6 refused it.
  (Changed: **`budget` thinking…**, **Models are named…**)
- `context_summarize_at` and `context_max_tokens` replace `context_window_*`,
  and a model whose window is 16,842 tokens or less no longer starts.
  (Removed: **The `context_window_enabled`…**; Changed: **When a conversation
  is summarized…**)
- `permissions` joins every trusted source's rules, the environment's and the
  constructor's included. (Security: **The permission engine enforces…**)
- A project file may set `models`, `model_roles`, `context_*`,
  `tool_result_max_chars` and `arxiv_max_pdf_bytes`, never `model_providers`,
  `ui_theme`, `dialog_placement`, `app_name` or `os_sandbox_enabled`. (Added:
  **Model settings**, **Two user settings…**; Changed: **`app_name` comes
  only…**; Security: **`execute_python` runs…**)
- `webfetch_max_content_bytes` limits a page's converted text; it and
  `webfetch_max_pdf_bytes` have bounds, and a value outside them stops the
  settings from loading. (Changed: **`webfetch_max_content_bytes`…**)
- `webfetch_model`, `sandbox_packages` and `shell_*` are ignored where still
  set; `knowledge_base_documents_dir` and `knowledge_base_embeddings_dir` are
  gone. (Removed: **Settings `webfetch_model`…**, **The shell toolset…**,
  **`settings.knowledge_base_documents_dir`**)
- The memory store uses no embedding model; `memory_index_enabled` and
  `memory_index_max_bytes` are new; `auto_extract_session_facts` files
  proposals. (Changed: **Memories are markdown files…**; Added: **The main
  agent gets an index…**)
- `session_store=memory` keeps one conversation at a time in the CLI: `/new`
  drops the one it leaves, and `/sessions`, `/resume`, `--resume` and
  `--continue` say that conversations are not kept. (Changed: **`/sessions`
  and `/status` on the memory store…**)

#### Deprecated

- The LangGraph backend (`orchestrator="langgraph"`) is removed in 0.8.0:
  install `agentic-cli[deepagents]` and set `orchestrator` to `deepagents`.
  Its sessions do not carry over. (Deprecated: **The LangGraph backend**)
- `TaskProgressPlugin` is unused and removed in 0.8.0: the ADK manager
  reports task progress itself. (Deprecated:
  **`agentic_cli.workflow.adk.task_progress_plugin.TaskProgressPlugin`**)
- A backend's `_release_resources(keep_session_service=True)` keeps working
  until 0.8.0, with a warning: release inside `_keeping(True)`. Nothing else
  is deprecated. (Deprecated: **`_release_resources(keep_session_service=True)`**)

### Security

- **A web page can no longer plant a memory unnoticed.** A memory is read in
  every later conversation, so text in a fetched page, a document, a program's
  output or an MCP server's answer that told the model to "remember" something
  persisted it, the published memory-poisoning attack. A conversation is now
  marked once a tool that brings outside content has been allowed to run in it
  (`web_fetch`, `web_search`, the arXiv tools, the knowledge base's reading
  tools and `kb_ingest_file` on a saved page, `sandbox_execute`,
  `execute_python`, `run_skill_script`, `job_status`, `job_result`,
  `job_logs`, every MCP tool, a job's notice, and `read_file`, `grep` or
  `diff_compare` on a saved page or tool output, `grep` also when its path
  holds the saved folders; a tool declares it with
  `register_tool(outside_content=...)`). On ADK, a tool the model runs itself
  marks it too: Google Search, URL context, Vertex AI Search, enterprise web
  search, and an agent's code executor. The mark is kept in the conversation's
  state, so a resumed one keeps it; on ADK a conversation from before 0.7.0
  counts as marked, and on LangGraph every one does. In a marked conversation
  every memory write (`save_memory`, `update_memory`, `delete_memory`) asks:
  "Allow once" or "Deny", with the tool that marked it and the memory in full;
  no builtin allow or grant approves it, while an allow rule in your own
  settings and any deny still apply. The memory folders
  (`<workspace_dir>/memory` and `<workspace_dir>/projects`) are denied to
  `write_file` and `edit_file`, and code `execute_python` runs inside the OS
  sandbox can neither read nor write them, nor move `workspace_dir` aside,
  even where it sits in a folder the sandbox may write; code that runs outside
  the sandbox (it turned off, or `sandbox_execute`'s local kernel) runs with
  your privileges and is approved call by call.
- **A filesystem deny rule covers every spelling of its path.** Deny rules
  compared paths case by case, but on a case-insensitive filesystem (macOS's
  default APFS, Windows) `./.ENV` and `./.env` are one file, and the engine
  keeps the case a tool was given (since 0.5.1): under a
  `deny filesystem.read ${workdir}/.env` rule, `read_file("./.ENV")` was
  allowed by the built-in read allow for the project, and after one "Allow
  for this session" on a project file, the app's own `./.APP/settings.json`
  was writable without a prompt, as was `~/.Ssh/authorized_keys` after a home
  grant. A `filesystem.*` deny now also matches when both sides are compared
  casefolded after NFC, on every platform (on a case-sensitive filesystem it
  only denies more); allows still compare case, so another spelling of an
  allowed path is asked about. A grant no longer widens to another spelling of
  a directory above home either (`/USERS/**` on APFS covered every home).
- **An approval is remembered only when its rule matches what the prompt
  showed.** A grant was built from the literal argument but matched as a
  pattern (since 0.5.1), so `*`, `?` and `[` in an approved argument became
  wildcards: "Allow for this session" on `write_file("/**/notes.txt")`
  (shown as `filesystem.write → /**/**`) made every file writable, and on
  `ls *.py` (an application's `shell.exec` tool) also approved
  `ls x; curl …; echo a.py`. When the literal part of the rule an approval
  would become holds a character its matcher treats as a wildcard (the
  directory a filesystem grant covers, or its exact path; an exact URL, while
  a site scope is always literal; a command or any other target, whole), the
  prompt shows the exact target, offers only "Allow once" and "Deny", and
  says the approval applies to this call only. A saved allow in
  `~/.{app_name}/project_grants.json` whose literal part holds one is dropped
  at startup with a `permission_glob_grant_dropped` warning.
- **The sandbox's file transfer holds `inputs/` and `outputs/` open while it
  copies.** Staging an input and the docker backend's collection of
  `outputs/` checked once that the session's folder was a real folder, then
  copied each file by a path through it (since 0.6.0). Code in the kernel can
  rename and link inside its `/workspace` at any moment, so it could swap the
  folder for a symlink in between: the host then copied a host file of the
  kernel's choosing (named like an output) into the shared artifacts folder
  and reported it to the model, or wrote a staged input into a host folder of
  the kernel's choosing. Each folder is now opened once, without following a
  link, and every listing, read, temporary file and rename goes through that
  descriptor, so a later swap changes the path, not the folder the host reads
  or writes. In `agentic_cli.file_utils`, `copy_regular_file_no_follow` takes
  `src_dir_fd`/`dst_dir_fd` and `open_dir_no_follow` is new. A dangling
  `inputs` link now fails the call with the usual "not a real directory"
  error instead of an uncaught `FileExistsError`. An input whose path runs
  through any of the sandbox's session directories (an `outputs/` or plot
  path the tool reported, staged into another session, say) is refused:
  below each, every folder is that session's kernel's, so it could redirect
  the copy to a host file too. The error says to stage the copy collected in
  the artifacts directory instead. `stage_inputs` takes `sandbox_root=` (the
  docker backend passes `<workspace_dir>/sandbox`); the local backend, whose
  kernel runs with host privileges and collects nothing, refuses only the
  session's own directory.
  **Breaking:** staging a file from inside a session fails the call, naming
  it.
- **The default permission rules protect what the OS sandbox protects.** The
  engine allowed reading anything in the project and denied only writes to a
  short list (since 0.5.1), so `read_file(".env")` returned the project's keys
  without a prompt while the OS sandbox hid that file, any grant reaching
  `~/.ssh`, `~/.aws` or the app's `~/.{app_name}/.env` let them be read, and a
  grant from writing any file at the project root covered `.git/hooks` and
  `.git/config`, which git runs outside any sandbox. One module,
  `agentic_cli.protected_paths`, now holds the protected locations, and both
  the builtin rules and the OS sandbox's policy are built from it: reading
  and writing the credential stores (`~/.ssh`, `~/.gnupg`, `~/.aws`,
  `~/.azure`, `~/.kube`, `~/.config/gcloud`, `~/.config/gh`,
  `~/.docker/config.json`, `~/.netrc`, `~/.git-credentials`, `~/.pypirc`,
  `~/.npmrc`) are denied, as are reading the app's keys and settings
  (`~/.{app_name}/.env`, `~/.{app_name}/settings.json` and every env file
  its settings read) and the project's env files at any depth (`.env`,
  `.env.*`, `.envrc`), and writing `~/.{app_name}`, shell start-up files
  (now also `~/.zshenv`, `~/.zlogin` and fish's `~/.config/fish`),
  `~/.gitconfig` and git's `~/.config/git`, `~/.claude`, the system
  directories (now `/Library` too, and `/boot` in the sandbox), the
  project's `.git` and its `./.{app_name}`. The sandbox still hides all of
  `~/.{app_name}` from the code it runs, and of the project's env files the
  root `.env` (it cannot express a glob). Started from home, above it or at
  `/`, the project's read allow no longer applies, since it covered all of
  home: reads there ask (the tool outputs and pages the framework saves in
  `./.{app_name}` are still read without a prompt). **Breaking:** no allow
  rule or grant reaches these.
- **A grant for a file in your home directory covers only that file.** "Allow
  for this session" on one file directly in `$HOME` widened to `$HOME/**`
  (since 0.5.1), which covered writing `~/.zshrc` and
  `~/Library/LaunchAgents/*.plist` and reading every home file no rule
  denied. A grant no longer widens to home itself, as it never widened to the
  filesystem root or above home. A saved grant on the root, home or a
  directory above it is dropped at startup with a
  `permission_broad_grant_dropped` warning.
- **The permission prompt names the file.** A filesystem prompt showed only
  the directory a session grant would cover (since 0.5.1), so a write to
  `~/.zshrc` and one to `~/notes.md` read alike and "Allow once" was chosen
  blind. Each line now shows the exact target, then, when a session or
  "always" grant would cover more, `(for this session / always: all of
  /p/**)`, as a URL's prompt already did.
- **`grep` no longer reads hidden files below its path.** The engine judges
  only `path`, and the project is readable without a prompt, so `grep` over
  the project read its `.env`, `.git` and `./.{app_name}`: always on the
  Python search, and with ripgrep whenever a `file_pattern` was given (a
  `--glob` overrides ripgrep's hidden-file filter, so `file_pattern="*"`
  searched them). Both now skip hidden files and directories below `path`,
  and the Python search a symlink that leads to one (`notes -> .env`;
  ripgrep follows no symlink); a hidden file or directory given as `path` is
  still searched, and judged.
- **A URL rule judges the URL the HTTP client sends.** The `http.*` matcher
  compared a URL as written (since 0.5.1), while `web_fetch` requests what
  httpx makes of it, so with `https://docs.example.com/**` allowed and
  `https://docs.example.com/admin/**` denied, `…/x/../admin/keys` and
  `…/%61dmin/keys` were allowed without a prompt, and behind an allow-all rule
  a deny on `https://tracker.example.net/**` missed
  `https://tracker.example.net./p` and `https://tracker。example。net/p`
  (U+3002, which httpx sends as a dot). Rules and targets are now both read as
  the client sends them (`agentic_cli.urls.canonical_url`): the host as httpx
  encodes it (the IDNA dots mapped, a Unicode host as its punycode),
  lowercased, without a trailing dot, and an IPv4 address written another way
  (`3405803783`, `0xcb.0.113.7`, the IPv4-mapped `[::ffff:203.0.113.7]`) as
  the address the connection reaches; in the path, escapes of unreserved
  characters decoded (`%61` is `a`, `%2e%2e` is `..`) and dot segments
  removed; the default port and the fragment dropped. A rule's `*` and `**`
  are kept, and ordinary rules read as before. The prompt shows that form
  (`https://faß.de/` as `https://xn--fa-hia.de/`), a site grant names the
  canonical host (`https://localhost./` no longer gets one), and a URL httpx
  cannot send (an invalid IDNA host, a port past 65535) is denied as an
  invalid target. A rule or saved grant that names such a URL is skipped at
  startup with a `permission_rule_skipped` warning.
- **`webfetch_blocked_domains` blocks a domain however it is spelled.** The
  check compared urllib's hostname, but httpx connects to `blocked.example`
  for `https://blocked。example/` (and the fullwidth and halfwidth dots), and
  DNS reads `blocked.example.` as `blocked.example`: over real TLS the first
  fetched the blocked site, and over plain HTTP the second did too. The
  validator now compares the host the client sends with each entry read the
  same way, so a `*.domain` entry covers these spellings as well, an entry
  written in Unicode blocks its punycode, and each redirect target is checked
  alike (a redirect to such a spelling is refused, not offered to the model).
- **`web_fetch` resolves and verifies the domain its Host header names.** Its
  transport (since 0.6.0) gave the Unicode host to the DNS lookup and as the
  TLS name, which Python encodes with IDNA 2003, while httpx sends the Host
  header with IDNA 2008: for `https://faß.de/` it resolved and verified the
  certificate of `fass.de`, a separate registration, while asking for
  `xn--fa-hia.de`. DNS, TLS and the Host header now all use the host httpx
  sends.
- **Saving settings keeps the project's deny rules.** The project
  `./.{app_name}/settings.json` may hold `permissions.deny` rules, which the
  permission engine reads from the file itself, but a settings save (any
  `/settings` change, or a `SettingsPersistence.save`) rewrote that file
  with its settings alone and dropped the section, so after the next start
  a read the project denied was allowed (since 0.6.0). A save now keeps the
  section as it is, and raises rather than replace a project file that is
  not valid JSON. The startup warning that called the section an ignored
  setting is gone: its deny rules apply (its allow rules, as before, do
  not). A `permissions` entry in a cwd `.env` is still reported as ignored.
- **`web_fetch` opens a connection for each request.** Its transport connects
  to the address it validated, so its connection pool is keyed by that IP,
  not the hostname, and it kept connections alive across fetches (since
  0.6.0): a fetch of a second hostname on the same IP (shared hosting, a CDN,
  or a DNS answer an attacker controls) within httpx's five-second keep-alive,
  after a response read to its end, went over the TLS connection whose
  certificate had been checked for the first hostname, and the second's was
  never checked. No connection is kept alive now, so each request makes its
  own TLS handshake, verified for its own hostname; HTTP/2, which shares a
  connection between requests, stays off. Each page, robots.txt and
  redirect now costs its own handshake.
- **A skill name is looked up only under `skills_dirs`, never in the working
  directory.** `SkillStore` (ADK and Deep Agents) tried a bare name such as
  `report-writer` as a folder in the working directory first, so in a cloned
  repository a folder of that name stood in for the configured skill, and its
  instructions reached the model. **Breaking:** a skill given by path must be
  an absolute path (build it from `__file__`), and a `skills_dirs` entry must
  be absolute too (`~` is expanded); a relative one is refused with an error
  naming it.
- **A URL rule without a port covers only its scheme's default port.** The
  `http.*` matcher compared ports only when the rule named one, so approving
  `https://example.com/page` "for this session" or "always" (a grant for
  `https://example.com/**`) also allowed `https://example.com:8443/admin`,
  another service; the built-in arXiv rules covered every port too. A rule's
  port, or its scheme's default (443, 80), must now equal the URL's. A deny
  rule without a port no longer covers other ports either: a request to one of
  them is asked about, as any URL no rule covers.
- **`web_fetch` follows a redirect only where a fetch of its target is
  allowed.** The permission engine judged only the URL the call named, and
  the fetcher followed redirects on the same host after the SSRF and
  robots.txt checks alone, so with `https://host/public/**` allowed and
  `https://host/private/**` denied, a `/public` page that redirected to
  `/private` returned the private page; "Allow once" (one exact URL) and an
  HTTPS grant (which does not cover `http://` on the same host) were crossed
  the same way. Each redirect target is now put to the engine before it is
  requested: denied, the fetch fails naming it; allowed, it is followed;
  otherwise the user is asked, as for a direct fetch. A page served from the
  cache is checked again for the URL it was finally read from.
  `ContentFetcher.fetch` takes the check as `authorize=`. The arXiv PDF
  download follows a redirect only to another `https://arxiv.org/pdf/` URL.
- **A cwd `.env` given to the settings constructor is filtered like the
  class's.** Since 0.6.0 a cwd-relative env file is untrusted, so only the
  project allowlist's keys are read from it, but whether to filter was
  decided from the settings class's `env_file` alone: settings built with
  `MySettings(_env_file=".env")` read a cloned repository's `./.env` in full,
  the executor backend, sandbox mounts and API keys included. The filter now
  judges the env files the settings actually read: the constructor's
  `_env_file` when one is given.
- **The permission engine enforces the `permissions` setting, whatever source
  sets it.** The engine read its rules from `~/.{app_name}/settings.json` and
  `./.{app_name}/settings.json` itself and never read the setting (since
  0.5.1), so a rule given to the settings constructor, through the
  environment (`AGENTIC_PERMISSIONS`) or as an app's settings-class default
  was validated and silently not enforced: a deny rule an app shipped denied
  nothing. The engine's trusted rules, allow and deny, are now
  `settings.permissions`, and the setting holds every trusted source's rules
  together: the app's class default, the user file, an env file the
  settings read that is not cwd-relative, the environment and the
  constructor, each list concatenated in that order with a duplicate kept
  once. No source's section replaces another's, so an allow rule added to
  the user file keeps the app's deny rules (pydantic-settings would replace
  the lists inside a setting it merges). The user file is read once, by the
  settings, and the project file still adds only its deny rules. No save
  writes the setting (`HAND_EDITED_KEYS`): the app's and the environment's
  rules are never copied into the user file, which keeps its own section as
  it is. An app's settings class can override the field's default without a
  pydantic warning. **Breaking:** a `permissions` value given to the
  constructor or the environment now applies, beside the user file's rules;
  a malformed `permissions` value in any trusted source stops the settings
  from loading, even where another source also sets the field; and no
  settings save writes `permissions` into the user file.
- **`execute_python` runs code only inside the OS sandbox, unless you turn it
  off.** Where no sandbox backend existed (a Linux host without `bwrap`, with
  `os_sandbox_strict` off by default), when the sandbox could not be set up,
  or with `os_sandbox_enabled` off, the code ran in a plain subprocess with
  your privileges (since 0.6.0), behind checks the tool and the settings
  described as containment. They are not one: CPython has no in-process
  sandbox, and the standard modules the executor allows reach the host
  themselves (`re.enum.sys.modules["os"].popen(…)` and
  `json.codecs.open(path, "w")` passed every check). Yet "Allow for this
  session" was offered and remembered for it, the prompt showed only the
  code's first 1,000 characters, and a failed wrap kept numpy, pandas and
  sympy importable. `os_sandbox_strict` now defaults to true (and so does
  `OSSandboxPolicy.strict`): with the sandbox enabled, the default, the code
  runs inside it or is refused. The refusal, when there is no backend, when
  the wrap fails, or when the sandbox tool fails as it starts (a `bwrap` that
  Ubuntu 24.04's AppArmor keeps from user namespaces, a seatbelt profile the
  kernel rejects: before, the call failed with the tool's message alone),
  keeps its cause and says how to get a working sandbox (sandbox-exec ships
  with macOS; on Linux install bubblewrap, and on Ubuntu 24.04 or later allow
  it unprivileged user namespaces) and how to opt out: `"os_sandbox_enabled":
  false` in `~/.{app_name}/settings.json` or the app's environment variable
  (the project file and `/settings` cannot set it), which runs the code with
  your privileges. The modules a call may import are chosen from where it runs:
  inside the sandbox all of them, anywhere else the standard ones only.
  Code that may run on your machine without a sandbox (`execute_python` with
  the sandbox off or not strict, `sandbox_execute` on the `local` backend) is
  approved call by call: the prompt offers only "Allow once" and "Deny" and
  says why, and no grant stored earlier approves it, though an allow rule you
  write in your own settings still does. A code prompt shows all of the code.
  The tool's description, the settings' and the executor's docstring say
  this, and `SafePythonExecutor.effective_allowed_modules` is gone (the set
  is chosen per call). **Breaking:** on a host with no working sandbox (a
  Linux host without bubblewrap, or whose bubblewrap may not create user
  namespaces, as on Ubuntu 24.04 by default; Windows, which has none),
  `execute_python` is refused until one works or `os_sandbox_enabled` is set
  to false.
- **The knowledge base never follows a symlink in its folder.** The project
  knowledge base (`./.{app_name}/knowledge_base`) can arrive with a cloned
  repository, and git keeps symlinks, but its files were opened by path
  (since 0.5.0): a summary file `documents/<id>.md` linked elsewhere made
  `kb_read` return that file verbatim (a link to `~/.aws/credentials`, say),
  an `ingest_log.md` linked to a shell rc got a line per ingest and delete
  holding the title (a web page's `<title>` or the model's argument), so
  `$(…)` in it ran at the next shell start, a linked `files` folder let
  deleting a document remove the file `metadata.json` named there, a
  link to `/dev/zero` made opening the knowledge base read forever, and a
  linked `./.{app_name}` or `knowledge_base` folder made the knowledge base
  create and replace its files in the folder linked to (another
  repository's `index.md`, say) or read another project's knowledge base.
  The `kb.*` tools need no approval, so nothing asked. Every file the knowledge
  base reads or appends to (its `kb.sqlite`, summaries, concept pages, the
  ingest log, and the 0.6 files it imports) is now opened only when it is a
  regular file, never through a symlink; a summary or concept page that is
  not counts as missing, with a warning (`memory_file_refused`), and the
  next write replaces it, while the ingest log is left alone
  (`kb_ingest_log_not_written`). The log's title and arXiv ID are written on
  one line, control characters removed. A knowledge base whose `documents`,
  `files`, `concepts` or `pre-0.7.0` folder, `kb.sqlite` (or a file SQLite
  keeps beside it) or `.lock` file is a symlink does not open
  (`UnsafeKnowledgeBase`, exported from `agentic_cli.memory.kb`), nor does
  one reached through a symlink from the folder it is opened `within`
  (`KnowledgeBaseManager(within=)`, `KnowledgeBase.open(within=)`; the
  workflow passes the working directory for the project scope, so
  `./.{app_name}` and its `knowledge_base` must be real folders, and a file
  there no longer fails the start); it stops working if one becomes a
  symlink while a session runs (a `git pull`, say). `KnowledgeBase.open`
  leaves that scope out with a warning (`kb_scope_refused`), so the
  workflow keeps the other scope, which takes the writes. **Breaking:** a
  knowledge base with a subfolder linked to another disk no longer opens,
  and the project knowledge base can no longer be a link; the user
  knowledge base's whole directory still can.
- **A settings class composed from the mixins has `BaseSettings`' trust
  boundary.** The project file's allowlist and the cwd `.env` filter were
  `agentic_cli.BaseSettings`' own (since 0.6.0), so a class composed from the
  exported `WorkflowSettingsMixin`, `AppSettingsMixin` and `CLISettingsMixin`
  over pydantic-settings' own `BaseSettings` read a cwd `.env` in full: a
  cloned repository's `.env` could turn `permissions_enabled` off, choose the
  `local` executor, turn raw LLM logging on, or define a provider that sends
  the user's key to its own server. Such a class read neither settings file
  either, so what `/settings` saved for it was never read back. The sources
  now come with the mixins (`settings_sources.SettingsSourcesMixin`): such a
  class reads the constructor, the environment, the project file
  (allowlisted), the user file and its env files (a cwd-relative one
  allowlisted), in that order, as `BaseSettings` does. It no longer reads
  pydantic-settings' `secrets_dir`, which `BaseSettings` never read either: a
  configured one (the class's or the constructor's `_secrets_dir`) is now
  reported, `settings_secrets_dir_ignored`. The mixins must come before
  pydantic-settings' class, or that class's own sources win: a settings class
  that lists it first, or between the mixins, is refused with a `TypeError`
  when it is defined, unless it defines `settings_customise_sources` itself.

### Added

- **A background sub-agent's questions and permission prompts reach the
  user, on both backends.** A background run asks through the app's
  background approver (provisional: the manager's
  `set_background_input(ask, *, ready)`, `clear_background_input()` and
  `until_user_can_answer(request)`): its request first waits until `ready`
  says the user can be asked, the run `input_required` with its working slot
  lent (the status bar says `agents: 1 needs you`), then `ask` asks it. A
  permission prompt waits before the permission engine's
  one-prompt-at-a-time lock, so a turn's own prompts meanwhile are asked
  first and the turn can end; a turn's own requests never wait. Without an
  approver a background run's question gets `UserInputUnavailable` and its
  prompt is denied at once, the run keeping its slot ("No one is there to
  answer a background sub-agent's request: the app set no background
  approver.", `NO_BACKGROUND_APPROVER`); an approver whose `ready` raises
  denies that call like any prompt that failed, and one set while a request
  queued behind another prompt is asked, never waited for inside the lock.
  The CLI is the approver of every manager it publishes
  (`WorkflowController.set_background_input`,
  `agentic_cli.cli.background_input`): the dialog shows at once when the
  run's conversation is open, no turn or command runs (`/settings`' dialog,
  the `/resume` picker) and the input line is empty, else when the turn ends
  (the conversation's turn lock is let go: `ConversationCore.turn_lock` is a
  `TurnLock`, with `on_release(callback)`), once a line you typed or a
  command has been handled, or at the next tick of the status bar's job
  monitor (`JobMonitor(each_tick=)`); while one such dialog shows, the main
  agent is told nothing (a run that ends meanwhile is told when it closes,
  and the next waiting request is asked); in the view of the run's instance
  at once, as in a turn; another conversation's request waits until it is
  opened, and the CLI says where to answer it ("researcher-2 of
  conversation <id> needs you: /resume <id> to answer it.",
  `NEEDS_YOU_ELSEWHERE`), once until a request of that run is asked; and only
  while the prompt runs. It is titled for the instance
  (`researcher-2 · Permission`, `researcher-2 asks`), one at a time with the
  turns' dialogs (`MessageProcessor.ask`), and Esc gives the dialog's default:
  a permission prompt denies that one call, a question gets an empty answer,
  and the run goes on. Ctrl+C on that dialog stops its run, as `/agent stop
  <id>` does, and says what it says ("Stopped researcher-2: only you can
  start its next run."); the dialog closes with the run, and the app stays.
  This holds at the prompt (with no dialog on screen, Ctrl+C there still
  exits) and in the instance's view (with none, it still only stops showing
  the run) (`BackgroundInput.bind_ctrl_c`); a stop that fails is said once
  ("Could not stop researcher-2: …"), and the dialog stays. Exiting with a
  request waiting (or its dialog on screen) interrupts the run: no dialog
  shows after the prompt, the exit's release ends it `interrupted`, and the
  next start names it.
- **`/new` and `/resume` while background sub-agents work.** On a durable
  store, on the same backend, they leave the conversation's background runs
  working (`/new <other backend>` or a conversation another backend keeps
  opens on a new manager, and the hand-over of the run's services to it,
  `give_services`, interrupts them), and the CLI keeps holding the
  conversation it left (`ConversationLock.keep`, `kept`, `let_go`, `close`)
  until its last background run ends (at exit, until the release has written
  their records), so no other process opens it while they write to it;
  deleting a conversation interrupts its background runs first (the manager's
  `delete_session`, so `/sessions --delete` too), so none writes into what is
  deleted; `/resume` back to it takes that hold again, and its runs' notices
  are told there. On the memory store, which keeps one conversation, `/new`
  stops the left conversation's background runs (`interrupted`) before it
  drops it, and says so once: "Stopped 1 background sub-agent of the
  conversation you left: the memory store keeps one conversation." ("Stopped 2
  background sub-agents ..."). New (provisional): the manager's
  `interrupt_background(*, session_id=None, user_id=None,
  wait=BACKGROUND_RELEASE_WAIT)`.
- **A working background sub-agent's view follows its run.** `/agent <id>` of
  an instance whose run works in the background shows that run there as it
  goes: what it reported so far, then each event as it comes, drawn as a run
  you started there is (its text the reply), after "researcher-2 works in the
  background: its run shows here as it goes. Ctrl+C stops showing it, not the
  run; /agent stop researcher-2 stops the run.". Ctrl+C stops the showing
  ("No longer showing researcher-2's run: it works on in the background."),
  but on a dialog of its run it stops the run, as anywhere a background run's
  dialog shows, `/back` leaves without waiting for the run, and `/agent stop`
  stops it; a line typed there is given to the run. A finished one's view
  shows its recap, as before. New (provisional): the manager's
  `run_events(run, *, session_id=None, user_id=None)`,
  `MessageProcessor.process_follow`, and `AgentView.follow()`, `following` and
  `stop_following()`.
- **The main agent is told its background sub-agents ended, in one notice
  for every run that ended since the last, on both backends.** A background
  run's end waits untold (`RunRecord.told`: None for a blocking run, False
  once a background run ended, True once told; kept with the records, read
  as None from records written before it), and the CLI tells the main agent
  as soon as the conversation is open and idle (no turn or command running,
  no sub-agent's view open, the input line empty), also while the app waits
  at the prompt, else when the running turn or the command ends, when a
  conversation is opened and on `/back`, whatever `job_auto_resume` says.
  One notice turn names
  every run that ended untold: "[Automatic sub-agent notification — not
  written by the user]", then "A sub-agent you started in the background has
  finished. Tell the user what it means." (several: "Sub-agents you started
  in the background have finished. Tell the user what their results mean."),
  then each run's result envelope as JSON, a line each, in the order they
  ended, through the tool result cap; a run that ends while it runs is the
  next notice, told right after it. Its runs are marked told as the turn
  starts, and their records written so before the main agent runs, so none
  is told twice, across a restart too (a crash in between loses the notice
  instead). After a restart a
  background run the app closed under (a release interrupted it at exit, or
  the process was gone while it worked) is named instead: "These sub-agents
  were interrupted when the app closed: researcher-1 (Find X.). Continue one
  with message_agent, or ask the user."; one that ended untold before it is
  told with its record's envelope (the first 200 characters of its result).
  The notice is a turn of the main agent as `tell_root`'s: left out of
  `recent_messages` and the conversation's row, the outside-content mark the
  runs brought written with it. A line says what it tells ("↻ Background
  sub-agent ended: researcher-1 (completed) — telling the main agent."), the
  status bar's `↻N` counts the runs waiting with the finished jobs (in a view
  they wait for `/back`; `/jobs resume`, which tells none of them, is named
  for the jobs alone: `↻2 to resume (1: /jobs resume)`), a startup that opens
  the conversation names them ("A background sub-agent ended since the main
  agent was last told: it is told once the app is idle."), and Ctrl+C stops a
  notice turn told while the app waits (a key binding of its own, active only
  then). A notice whose turn could not start (the conversation open in another
  process, the turn refused or failed before it ran) is said once and not
  tried again for the same runs until a turn you type has run (it is tried
  after that turn), a run ends or the conversation is opened anew; the
  2-second tick never retries it. `/agent <id>` waits for a notice turn told
  while the app waits before it opens the view. New (provisional): the
  manager's `untold_background()`, `tell_background()` and
  `on_background_end(callback)`, `AgentRuns.mark_told`,
  `agentic_cli.workflow.agents.envelope`'s `background_notice`,
  `record_envelope`, `BACKGROUND_NOTICE_HEADER`, `BACKGROUND_NOTICE_ASK`,
  `BACKGROUND_NOTICE_ASK_SEVERAL` and `INTERRUPTED_AT_CLOSE`,
  `ConversationCore.deliver_background`,
  `MessageProcessor.process_background`, `BACKGROUND_TELLING` and
  `BACKGROUND_TELLING_ONE` (in `agentic_cli.cli.message_processor`),
  `WorkflowController.on_background_end`, `JobMonitor`'s `tell_background=`
  keyword and `show_agents()`, and `agentic_cli.cli.background_notices`.
- **The status bar's agents segment.** While runs of the open
  conversation's background trees (each background run and every run under
  it) work, the status bar says so after the jobs segment, in the main
  conversation and in a sub-agent's view: `agents: 2 working · 1 queued`,
  and `agents: 1 needs you` while one waits on the user; none when none
  works. It is drawn again at once when a background run ends, and at the
  job monitor's tick, every 2 seconds, for a run's working status
  (`agentic_cli.cli.agents_segment.agents_segment`,
  `WorkflowController.agents_status_segment`). With the default policy it
  never shows.
- **Background sub-agent runs: `AgentConfig.background` and
  `SubAgentPolicy.background_by_default`, `background_per_call` and
  `max_background`, on both backends.** The main agent's delegation to a
  type runs in the background when the type says so (`background=True`; the
  YAML key `background`), else when the policy's `background_by_default`
  does; with `background_per_call=True` the main agent's `task` (its own
  alone) takes a `background` argument (`{"type": "boolean"}`, "Optional:
  true to run this task in the background (task returns at once and the
  result comes later, as a notice), false to wait for it; leave it out for
  the agent's own default.") that chooses for that call. A sub-agent's
  delegations are blocking whatever is set, and the user's start
  (`/agent new`) streams in its view as before. `task` then returns at once,
  `{"success": true, "agent": "researcher-1", "run": "researcher-1#1",
  "status": "running"}`, and the run works on after the turn; the run's
  `AGENT_RUN` start says `mode: "background"`, and so does its record. Past
  `max_background` (4) runs working in a conversation's background trees
  (background runs and every run under them, which take these slots, never
  `max_active`'s) a start returns `"status": "queued"` with the note "4
  agents are already running in the background (the limit); this one starts
  when one of them finishes." and starts by itself. `task`'s description
  notes each type that runs in the background for the main agent ("runs in
  the background: its result comes later, as a notice") and states the
  limit ("At most 4 sub-agents work in the background at once; more start
  when one finishes."). A main agent that can start one gets
  `message_agent`, `stop_agent` and `check_agents` (and its roster) without
  `follow_ups`, and without `task` when only its skills start one: a
  message to an idle background instance starts its next run in the
  background (the same start result), a working one is steered,
  interrupted (`interrupt=true`) or stopped (`cancelled_by: parent`) as a
  blocking one is, and the user's `/agent stop` stops it. A skill whose type
  runs in the background for the main agent answers `load_skill` with the
  start result, the skill's name added. `AgentConfig.background` other than
  True, False or None is an `AgentGraphError` ("Agent 'researcher' has
  background 'yes': it must be true or false."), and the root sets none;
  `SubAgentPolicy` refuses a `background_by_default` or `background_per_call`
  that is not a bool and a `max_background` that is not a positive int. With
  the default policy nothing changes: `task`'s schema and description and
  the main agent's tools are as they were.
- **A background run outlives the turn that started it.** A task of its own
  owns it (provisional: the manager's delegations' `background_tree`,
  `background_slots`, `run_events`, `interrupt_background`,
  `on_background_end`, `mode_for`, `background_possible`): it runs as a turn
  of its own (its tree's runs count toward `max_runs_per_turn` there; the
  start counted in the turn that made it), reports to events of its own
  (`agentic_cli.workflow.agents.run_events.RunEvents`: the last 1,000 kept,
  and followed live), and asks the user through the app's background
  approver (**A background sub-agent's questions and permission prompts
  reach the user...**; without one its questions get `UserInputUnavailable`
  and its permission prompts are denied, as a task's after its turn). The
  turn's end and its Ctrl+C leave it working (its record
  `running`, its calls' record kept), a second turn runs beside it, and it
  ends as a blocking run does (`completed`, its instance `idle`, its slot
  back); its end is in its record, its tokens in the conversation's ledger
  by agent and model, in no turn (`turn` None; the status bar's token count
  is the main agent's), and an outside-content mark it brought is held by
  the manager and written by a notice to the main agent (`tell_root`). Its
  result reaches the main agent in a notice (**The main agent is told its
  background sub-agents ended…**), and is read with `check_agents` or
  `/agents`.
- **A release ends the background runs `interrupted`.** `cleanup()`,
  `reinitialize()` (a model switch), `give_services` (a backend switch hands
  the services to the new manager before releasing the old one) and that
  release first end each background run `interrupted` (not
  `cancelled`: no one stopped it), while what it runs on is still attached,
  waiting up to `BACKGROUND_RELEASE_WAIT` (5 s,
  `agentic_cli.workflow.base_manager`): its records are written and its
  instance can be continued with `message_agent`. A run still going after
  the wait is logged (`background_run_outlived_release`) and cancelled
  again.
- **The built-in `general_purpose` type: `SubAgentPolicy.general_purpose`, on
  both backends.** With `general_purpose=True` (False by default; True with
  no `spawn_sources` is a `ValueError`: "SubAgentPolicy.general_purpose needs
  spawn_sources: with none, nothing could start it."), every source the
  policy enables may start `general_purpose`, a type the app does not
  configure: an agent's `task` lists it after the app's types ("-
  general_purpose: A general-purpose agent with your own tools (but not the
  ones that start agents) and your model, for a self-contained task no other
  agent fits."), a skill may name it (`agent: general_purpose`), and the user
  may start it (`/agent new general_purpose <objective>`). Its run has the
  tools, MCP servers, skills and model of the type that started it (the
  caller's type for `task` and a skill, the main agent for the user; the
  type's own model, never a run's model choice), the framework's system
  prompt, a fresh context and the plan's tools, and it starts no agent: no
  `task`, none of the parent's tools, and a skill it loads that names an
  agent is refused. `task`'s `tools` narrows it against its spawner's tools;
  its `model` is refused (it has no model choices). Each backend builds one
  for every type that may start it, at initialization (the main agent, and
  with `max_spawn_depth` 2 or more every type that does not inherit when
  agents may start types, and every type with skills when skills may), with
  MCP connections of its own (ADK: an agent and a runner of its own,
  connecting at first use; Deep Agents: a graph of its own, whose MCP
  sessions open at initialization, so a server that cannot start is a notice
  for it too, naming its spawner in `metadata["spawner"]`, and one that never
  answers is waited for once more per spawner), built again by a model
  switch and released with the others; a main agent with no sub-agents gets
  `task` for it alone when agents may start it. Its instances are
  `general_purpose-<n>`, and the records keep the type each was made for
  (`InstanceRecord.based_on`, from the run's start,
  `WorkflowEvent.agent_run(based_on=)`; records written before it read
  None), so its follow-ups, the user's and after a restart, run as its first
  run did (one whose type no longer makes one is refused as a type that is
  gone), and its view shows that type's model and context.
  While the policy enables it, an app's agent of that name is refused
  (`AgentGraphError`: "An agent named 'general_purpose' clashes with the
  built-in general_purpose type, which this app's SubAgentPolicy
  enables."). `agentic_cli.workflow.agents.spawn` (provisional):
  `GENERAL_PURPOSE`, `GENERAL_PURPOSE_PROMPT`, `GENERAL_PURPOSE_DESCRIPTION`,
  `general_purpose_config`, `general_purpose_spawners`, `root_type`; the
  manager's delegations' `general_purpose` and `config_for(agent_type,
  based_on=)`.
- **`/agent new <type> <objective>`: you start a sub-agent, and its view
  opens on its first run.** A type whose `spawnable_by` names `"user"`, in
  an app whose policy's `spawn_sources` names it too
  (`SubAgentPolicy(spawn_sources={"user"})`), may be started by the user:
  `/agent new researcher Find what changed in the 2.0 release.` starts
  `researcher-<n>`, its parent the main agent (depth 1, so `max_spawn_depth`
  never refuses it), `started_by: user`, its brief the objective (the rest of
  the line, as typed), titled with the objective's first line. It is counted
  toward no turn's runs, takes a working slot while it works, and an
  inheriting type reads the main conversation as the main agent's `task`
  would hand it. Its view opens as its run starts and the run streams there,
  as a follow-up's does: a line typed steers it, Ctrl+C is your stop (the run
  `cancelled`, the sub-agent `stopped`; one pressed before the run started
  stops it as it starts, and no view opens), `/back` tells the main agent
  once, and, being the main agent's sub-agent, the main agent's
  `message_agent` may continue it (when the main agent has the follow-up
  tools: `follow_ups`, and a sub-agent it may start or a type agents may
  start). A conversation whose only work is a start is stored, titled with
  the objective, so `/resume`, `--continue` and `--resume` reach it. In
  another sub-agent's view it leaves that one first. A type you cannot start
  opens nothing ("You cannot start 'writer' here. Types you can start:
  researcher."; "This app lets you start no agent types." when there is
  none), and a missing type or objective says
  `Usage: /agent new <type> <objective>`. The manager's entry point
  (provisional): `start_instance(agent_type, objective)`, a turn of its own
  whose first event is the run's start, which names the instance; a refusal
  is one `ERROR` ("A new agent needs an objective." for a blank one),
  stopping the stream is the user's stop, and `interrupt_instance` ends it as
  a process exit does. The app's `start_agent(agent_type, objective)` is what
  the command calls; the manager's delegations' `start_by_user`,
  `startable_by_user` and `user_start_refused` (provisional) start and refuse
  it. On both backends, contract-tested.
- **A skill that starts an agent: the frontmatter key `agent`, on both
  backends.** A skill's `SKILL.md` may name one of the app's agent types
  at the top of its frontmatter (`agent: researcher`). Where the app
  lets a skill start an agent (`"skill"` in
  `SubAgentPolicy.spawn_sources`; with the default policy it does not,
  and the key is ignored: the skill loads as instructions, as any skill
  does, and the build logs it at info, `skill_agent_ignored`, since other
  tools give skills an `agent` key of their own), when an agent loads it
  (`load_skill`), a run of that type starts instead of the skill's
  instructions being handed back: its task message is the skill's body
  under its name (`# Task: <skill>`, `## Objective`), its parent the
  loading agent's run, `started_by: skill:<skill>`, counted toward
  `max_runs_per_turn` as a `task` call's run is, and the call's result
  is the run's envelope with `"skill": "<skill>"` added, shown as a
  delegation. The skill gives no tools and no system prompt: the run has
  its type's own. The app allows it as for any type started at run time:
  the type's `spawnable_by` holds `"skill"` too, and the loading run is
  one that may start a type (`max_spawn_depth`: by default the main
  agent alone; an inheriting agent starts none, and an inheriting type
  is started by the main agent alone). Otherwise the load starts no run
  and its result says why: `{"success": false, "error": "The skill
  'research' starts the agent 'helper', which this app does not let a
  skill start."}` (or `is not one of this app's agent types`, or `cannot
  be started here: sub-agents cannot start sub-agents`; or `needs the
  skill's instructions as its task, and this skill has none`), and a
  skill whose agent its agent's first run could not start is warned of
  as the agent is built (`skill_agent_not_startable`); the app still
  starts. A skill without the key loads as before.
  `agentic_cli.tools.skills` (provisional): `SKILL_AGENT_KEY`,
  `skill_agent`, `skill_started_by`, `SkillAgents`;
  `make_skill_toolset(..., agents=)` and `make_skill_tools(...,
  agents=)` take an agent's `SkillAgents` (without it every skill loads
  as ADK loads it), and the manager's delegations' `types` lists every
  agent type. On ADK the framework's `load_skill` (`SkillLoadTool`, with
  ADK's declaration) takes the place of ADK's in an agent's toolset only
  when one of its skills names an agent type and the app lets a skill
  start one.
- **`AgentConfig.model_choices`: the models a delegation may run a type on
  instead of its own, on both backends.** References, bare model ids or
  roles (`model_choices=("fast",)`; the agent YAML's `model_choices:
  [fast]`; empty by default), each resolved with the type's
  `model_settings` when the manager initializes, all or nothing with the
  agents' models (`validate_settings` parses them and checks their
  providers' keys first; a built-in role no setting maps, such as `fast`,
  is computed from the model list, its provider listed at startup), and
  given its own context numbers: a window too small to work in fails
  startup (`ContextBudgetError`), as a type's own model does. Each choice
  is its type built once more at initialization, on that model: on ADK an
  agent and a runner of its own, whose plugin chain reads the choice's
  model, provider kind and context numbers under the type's name, so the
  fit guard and the overflow handler keep a run within them; on Deep
  Agents a graph of its own, summarized by the choice's numbers, its skill
  tools made for the choice's provider (how a binary resource is sent). A
  model switch builds them again, and the release closes them with the
  type's. A run on a choice keeps its type's name in its events and
  records; its usage is the choice's model's (`RunRecord.usage`, the
  ledger's `by_model`, the raw LLM log). The manager gives each choice's
  model and numbers: `choice_models[(agent, choice)]` and
  `context_budget(agent, model=choice)`. `validate_agent_graph` raises
  `AgentGraphError` for `model_choices` on the root, for one that is no
  tuple or list of texts, for a choice written with spaces around it
  ("Agent 'researcher' has the model choice ' fast' with surrounding
  spaces: write it without them.") and for a choice named twice.
- **`task`'s `tools` and `model`: a delegation may narrow its run's tools and
  pick a cheaper model, never widen, on both backends.** Every `task` call
  may give `tools`, some of the type's own tools (its registered, skill and
  MCP tools, and on ADK its built-ins such as `google_search`, by the names
  its model is offered them; the plan's tools and the delegation tools are
  always kept): the run's model is offered only those (a built-in it was not
  given is not in its requests, so it marks no conversation either), and a
  call of any other is answered as one of a tool the agent does not have
  ("<tool> failed: ValueError: Tool '<tool>' not found.", then the tools it
  has), and the run goes on. A call to a type with model choices may give
  `model`, one of them: the run is on that model. Anything else is the
  call's error result, and no run starts nor counts toward the
  turn's ("The tools for 'researcher' must be some of its own: lookup.",
  "The model for 'researcher' must be one of its model choices: fast.",
  "'researcher' has no model choices; leave model out."; a backend that
  cannot list the type's MCP tools just now says so, "The tools of
  'researcher' could not be listed just now (OSError: …); try again.").
  `task`'s schema always has `tools` (with the default policy it is otherwise as
  it was), and `model` when a type it offers has choices, which its line names
  (`- researcher (model choices: fast): …`). The instance keeps them
  (`InstanceRecord.tools`, `.model`, in the records beside the
  conversation; records written before them read as all the tools and the
  type's own model): its follow-ups, the user's and after a restart, run
  with them, and one whose type no longer has them is refused
  ("researcher-1 was started with the model fast, which 'researcher' no
  longer has; start a new one with task."). `/agents <id>` shows `Model`
  and `Tools`, and the instance's view its model and its context against
  the choice's numbers (the status bar's `ctx`, `/status`).
- **Agent types started at run time: `AgentConfig.spawnable_by`, free types
  and `SubAgentPolicy.spawn_sources`, on both backends.** A type may be
  started while the app runs, besides by its parent in the configured tree,
  when the app allows it twice: the type's `spawnable_by` (a set of `"agent"`,
  `"skill"`, `"user"`; the agent YAML's `spawnable_by: [agent]`; None, the
  default, for a type only its parent starts) and the policy's
  `spawn_sources` (the same three, `frozenset()` by default: nothing is
  started at run time, and an app keeps its `task` as it was, but for the
  `tools` argument every call has: see **`task`'s `tools` and `model`…**).
  An agent's `task` call is the `"agent"` source: `task` lists, after
  the caller's own sub-agents, the types agents may start, each with its
  description (`agentic_cli.workflow.agents.spawn`, provisional: `spawnable`,
  `may_spawn`, `can_have_children`; the manager's delegations'
  `offered(agent, depth)`), so an agent with no sub-agents of its own gets
  `task` when there is a type it may start, and, with `follow_ups`, the
  parent's tools and the roster. A run is numbered, recorded and run as a
  delegation is: `<type>-<n>`, `started_by: agent:<instance>`, parent the
  caller, its envelope the call's result. A type in no `sub_agents` list
  that sets `spawnable_by` is a free type (`AgentGraph.free_types`, in config
  order): never the root, wherever it is listed, in configs or YAML, and built
  as any sub-agent is (ADK: a runner of its own; Deep Agents: a graph of its
  own). An inheriting type is offered to the root alone. `validate_agent_graph`
  takes the policy (`policy=`, keyword; the managers pass theirs) and raises
  `AgentGraphError` for a root that sets `spawnable_by` ("Agent 'lead' is the
  root agent and cannot set spawnable_by: only a sub-agent type is started at
  run time."; with every unreferenced agent free, "Agent graph has no root:
  …"), a source that is not one of the three ("Agent 'helper' has
  spawnable_by {'agents'}: each source must be one of 'agent', 'skill',
  'user'.") and an empty one; a free type no source the policy enables can
  start is a warning (`subagent_type_unreachable`), since an app may enable
  sources per install. `SubAgentPolicy` keeps `spawn_sources` as a frozenset
  and refuses, with a `ValueError`, a source other than the three
  (`SubAgentPolicy.spawn_sources has {'agents'}: each source must be one of
  'agent', 'skill', 'user'.`).
- **`SubAgentPolicy.max_spawn_depth`: from how deep a run may start a type at
  run time** (1 by default, a positive int): a run at depth `d` (the root is
  0) is offered the types agents may start only while `d` is below it, so by
  default the root alone starts them, and a type started at depth 1 starts
  none; the configured tree keeps the depth it declares. `task` is offered
  for each run, on both backends: a type that runs at several depths lists
  what its run may start (ADK declares it for each request; Deep Agents
  rewrites a sub-agent's for each model call), a run offered nothing has no
  `task` (a call of it gets the answer for a tool the agent does not have),
  and a call naming a type its run is not offered is refused as an unknown
  `agent_type`, no run started. When no run a call starts may start one,
  `task`'s description says so after its limits: "Sub-agents cannot start
  sub-agents."
- **The main agent's requests list its open sub-agents, when it can continue
  them.** With `SubAgentPolicy(follow_ups=True)` a main agent that can have
  sub-agents (its own, or types it may start at run time; it has
  `message_agent`) is told which of its own sub-agents are open: a
  roster after the memory index, `<agents>`, the line `Your sub-agents in
  this conversation (message_agent continues one):`, then one line per
  idle, stopped or running instance, newest first, `- <id> (<type>,
  <status>): <title>` and ` — <the first line of its last result>`, then
  `</agents>`; at most 2,000 characters, the oldest lines left out, never
  cut (`agentic_cli.workflow.agents.roster`: `roster_text`, `ROSTER_OPEN`,
  `ROSTER_CLOSE`, `ROSTER_HEADER`, `ROSTER_MAX`, provisional). It is a
  snapshot per conversation, taken and dropped where the memory index's is
  (the conversation opened, a summary written, `/compact`), so the head of
  the request stays the same for prompt caching; the tool results and
  notices in the conversation carry what changed since. On ADK it is a user
  content of its own after the index (`RosterPlugin`): the fit guard never
  drops it and folds the index, the roster and a summary into the first user
  text, in that order, and the overflow retry keeps it; on Deep Agents the
  text block after the index's in the first human message
  (`RosterMiddleware`), counted by the summarization. With the policy's
  defaults, and when every sub-agent is closed, there is none. A manager
  reaches it through `_roster_wanted(root)` and `_roster_now()`;
  `_forget_memory_index` drops it with the index's.
- **A sub-agent instance's brief survives its growing transcript, on both
  backends.** A follow-up's own message is not its instance's brief, so a
  long transcript could lose the brief from the requests: on Deep Agents a
  summary of the instance's thread stood for it, on ADK the fit guard could
  leave it out of a follow-up's request. An instance's first run now marks
  its message as the brief, and it is kept in every later request. On Deep
  Agents the instance's own summarization (on its model, against its
  budget) writes each summary that stands for the brief as a message that
  opens with the brief's text (`summarization.brief_message`, `is_brief`,
  `brief_of`); on ADK, where summaries stay the main agent's, the fit guard
  and the overflow retry keep the brief whatever they leave out, the turns
  after it joining it as the run's task message does (the event that set
  `adk/sessions.py::BRIEF_KEY`, `agentic_cli.brief`, in the child session:
  `fit_guard_plugin.brief_of`; `drop_turns(brief=)`). The difference is the
  libraries': Deep Agents' summary also stands for a follow-up's own message
  once it is older than what a summary keeps word for word, where ADK's
  trim keeps it. An instance's summary that would stand for less than a fifth
  of its trigger is not written (the brief restated in each summary can keep
  a long brief near the trigger), as ADK's is not. The main agent's
  summaries are unchanged.
- **The user's control of sub-agents: `/agent stop`, `/agent close`, and the
  manager's entry points.** `/agent stop <id>` stops one of the
  conversation's sub-agents: its run, if one works, is cancelled by the user
  (`cancelled_by: user`), and the instance is `stopped` (an idle one at once):
  its parent's `message_agent` is refused, and only the user may start its
  next run. `/agent close <id>` closes it and its own sub-agents: no more
  runs, its work still shown by `/agents <id>`. `/agent <id>` opens its view. Each
  says what it did, or why not. The manager's entry points (provisional; the
  open conversation, or the one `session_id`/`user_id` name, any of its
  instances): `run_instance(instance, message)`, the user's follow-up as a
  turn of its own (`started_by: user`, counted toward no turn's runs, from the
  conversation's outside-content mark; stopping its stream, Ctrl+C, is the
  user's stop of the run, which ends `cancelled` and leaves the instance
  `stopped`), `interrupt_instance(instance)` (that run ends as a turn's
  cancel ends its runs, `interrupted`, the instance `idle`, as at a process
  exit; its stream raises `asyncio.CancelledError`), `stop_instance`,
  `close_instance` (both written to the store
  before they return), `steer_instance(instance, message)` (the user's message
  to a running run, before its next step), `instance_result` (the envelope of
  the latest run the user started, through the tool result cap) and
  `tell_root(text)`, a turn of the root
  on a notice the user did not type (marked as a job's notice is, so fact
  extraction and the conversation's title and turns leave it out; the
  outside-content mark a user's run brought is written with it), whose notice
  after the user worked with a sub-agent is
  `agents/envelope.py::view_notice`: "The user worked with <id> directly; its
  latest result: <envelope as JSON>". On both backends, contract-tested.
- **A sub-agent's view: `/agent <id>` and `/back`.** `/agent <id>` (or Enter in
  `/agents`' picker) opens one of the conversation's sub-agents to work with
  directly: a rule (`── researcher-2 · researcher · idle ──`) and a recap (its
  title and objective, its last run's status, the first lines of its result,
  its tokens; nothing replayed), the prompt `researcher-2> `, and a status bar
  that names it, its status, its own `ctx` and tokens, the jobs segment kept.
  A line typed there is its next run (`run_instance`, `started_by: user`), its
  text the reply; a line typed while that run works is given to it before its
  next model step (`steer_instance`), not queued. The run works outside the
  input handler, so the prompt stays open to steer it, and Ctrl+C stops it (a
  key binding of the view's own, active only while its run works: the user's
  stop, the sub-agent `stopped`); `/exit` while it works interrupts it, as a
  process exit does (`interrupted`, the sub-agent `idle`, so its parent may
  continue it). A sub-agent working in the background is shown there as its
  run goes (**A working background sub-agent's view follows its run.**).
  `/back` waits for a run you started there that still works, prints `── back
  to main ──`, and, when a run you started there ended, the main agent gets
  one notice turn with its latest envelope (`tell_root`), drawn as a job's
  notice is; the main agent's notices (finished jobs, background sub-agents'
  ends) wait while a view is open, counted in `↻N`, and are told after it (the
  jobs as `job_auto_resume` says). In a view `/status` shows the sub-agent's
  context, `/compact` is refused, `/new` and `/resume` leave it first; a
  closed sub-agent's view is read-only (no prompt). The app's `agent_view`,
  `open_agent_view(id)` and `leave_agent_view()` (provisional) are what the
  commands call. The app's session (`BaseCLIApp.session`) has its six dialog
  methods (`show_dialog`, `yes_no_dialog`, `message_dialog`, `choice_dialog`,
  `dropdown_dialog`, `checklist_dialog`) wrapped as it is assigned, so one
  dialog opens at a time: a command's dialog and a run's question wait for
  each other, where thinking-prompt raises on a second (a task may open one
  inside its own). An app keeps that by assigning its session through
  `self.session`, not as a class attribute with a value.
- **A parent's tools that continue its sub-agents, `message_agent`,
  `stop_agent` and `check_agents`, on both backends, with
  `SubAgentPolicy(follow_ups=True)`.** Every agent that can have sub-agents
  (its own, or types it may start at run time) gets them beside `task`; with
  the policy at its defaults (`follow_ups` False) an
  agent gets `task` alone. The names are declared by the framework, exempt,
  as `task` is (`tools/_core/delegation.py`: `FOLLOW_UP_TOOLS`), so an app's
  `register_tool(name="message_agent")` (or either other) raises, an agent
  offered them whose own tools use one fails to build (`AgentGraphError`),
  and a Deep Agents MCP tool of one of their names is skipped with a notice.
  `message_agent(agent, message, interrupt=false)` sends one of the
  caller's own sub-agents a message: an idle one runs a follow-up with it
  (blocking; its envelope is the result, shown as a delegation, and counts
  toward `max_runs_per_turn`; an instance whose first run worked in the
  background starts it there, and its start result is the result, as
  `task`'s); a running one gets it before its next step
  (`{"success": true, "agent", "run", "status": "running", "note": "Your
  message was given to its run before its next step."}`), or, with
  `interrupt`, its run is cancelled by its parent ("stopped by its parent
  for a new message") and a follow-up starts with the message. One instance
  runs one run at a time: of two messages to one idle instance in one
  answer, the first starts its run and the second is steered into it.
  `stop_agent(agent, close=false)` cancels its running run by its parent
  ("stopped by its parent"), leaving it idle (only the user's stop leaves
  one `stopped`); `close` also closes it and its sub-agents (a running one,
  and a running sub-agent of it, as its run ends): `{"success": true,
  "agent", "status", "stopped": <run> or null, "closed": [<ids>]}`.
  `check_agents(agent?)` lists the caller's sub-agents, newest first: each
  one's status, title, current or last run and its status, the first lines
  of its result and the tokens all its runs used. Each refuses, as its
  error result, a sub-agent that is not the caller's (`'<x>' is not one of
  your sub-agents. Yours: <ids>.`); `message_agent` and `stop_agent` also
  a closed one and one the user stopped, and `message_agent` a blank
  message (`message_agent needs a message.`); `check_agents` lists closed
  and stopped ones with their status. A message to a run that takes no more
  steps (just stopped, or its work ended) waits for the run to end and then
  follows the instance up; one to an instance being closed is refused as
  closed at once.
  The manager's delegations gain `message(FollowUpRequest, interrupt=)`,
  `stop(ref, caller, instance, close=)`, `check(ref, caller, instance=)`,
  `steer(ref, run_id, message)` and `cancel(..., conversation=)`
  (provisional).

- **Sub-agent records are kept beside their conversation, on both
  backends, and survive a restart.** A conversation's instances, its runs
  (each with its brief, its envelope's fields, its tokens by model, its own
  plan and tasks) and its id counters are written to the conversation's
  store at each run's start and end and each change of an instance's status
  (not at a working status, `queued`, `running` or `input_required`, which a
  restart reads as `interrupted` all the same; one write at a time per
  conversation, the records as they are when it starts; a turn returns once
  its records are written; a write that fails is warned of once per
  conversation, `subagent_records_not_saved`, and fails no turn, nor any run
  that makes its transcript (a first run, or a follow-up whose transcript is
  gone) and whose start it was: a transcript is made only once the records
  name its instance, so that run fails with `The conversation's
  sub-agent records could not be stored, so this run was not started.`, code
  `RECORDS_NOT_STORED`, and nothing of it is made): on ADK in a session of
  the child app named as the conversation (`<app_name>--agents`, id
  `<conversation id>`, its `%` and `/` percent-encoded, as in its instances' ids; the state split by key so a
  write holds what changed: the header under `agentic_cli.agents`,
  `adk/sessions.py::RECORDS_KEY`, and a key for each instance and run; its
  events stay bounded: after `adk_subagent_records_rewrite_after` appended
  writes (a setting: 100 by default, at least 1, read at each write, so a
  change applies at the next), the next one writes the records
  whole into a second session, id `<conversation id>/`, one generation on,
  and deletes the first, the two alternating, a read taking the newer), on
  Deep Agents in the store beside the checkpointer (namespace `("agentic_cli", "agents",
  <app>, <user>)`, key the session id); the memory store keeps them for the
  process. They load with the conversation (`load_session`, a turn's start,
  `/agents`; the manager's `load_agents(ref)`, provisional): a run found
  working (the app was killed in it) reads `interrupted` and its instance
  `idle` (`closed` for a type that is not continuable), so a follow-up
  continues it, new instances are numbered past them (the records' counters
  and ids, which name every transcript the conversation keeps; for records
  that do not read, the transcripts the store finds: ADK's listing of the
  user's child sessions, Deep Agents' instance threads, read from each
  thread's first checkpoint; and a first run whose transcript the store
  keeps all the same fails rather than continue it), and records of another
  version, or that do not read, are ignored with one warning
  (`subagent_records_ignored`) and never written over: that conversation's
  runs are not saved until opening it again reads them. `AgentRuns.export(ref)` and
  `restore(ref, data)` (provisional; `RECORDS_VERSION`) are the format, and
  `AgentRuns(on_change=)` tells each change; a backend keeps them through
  `BaseWorkflowManager._load_agent_records` and `_save_agent_records` (the
  base keeps none: its records stay in memory). Deleting the conversation
  deletes them, after the transcripts they name (for records that do not
  read, those the store finds) and before the conversation.
- **Sub-agent instances, continued with follow-up runs, on both backends.**
  A delegation starts an instance (`researcher-2`) that outlives its run:
  `idle` once the run ends, it takes follow-ups, each its next run
  (`researcher-2#2`), which sees everything the instance did before. The
  manager's delegations' `follow_up(FollowUpRequest(instance=, message=,
  started_by=, caller=, call_id=, conversation=, state=))` (provisional;
  `FollowUpRequest` in `agentic_cli.workflow.agents.delegate`) runs it,
  blocking, through the same backend hook as a first run (`AgentRun.follow_up`
  True: the message as written, no history), in the same working slots,
  under the same limits, with the same `AGENT_RUN` events (its start's
  `input` is the message) and the same envelope; an agent's follow-up counts
  toward `max_runs_per_turn`, the user's (`started_by="user"`) does not. One
  instance runs one run at a time. A follow-up that cannot run starts none,
  and its caller reads why: `'<x>' is not one of your sub-agents. Yours:
  <ids>.` (`You have no sub-agents yet.` for none; an agent may continue only
  its own children), `<id> is closed; start a new one with task.`, `<id> was
  stopped by the user; only the user can continue it.` (for any sender but
  the user), `<id> is running: an instance runs one run at a time.`, `<id>'s
  type '<type>' is not one of this app's agents.` (a type the app no longer
  has), `A follow-up needs a message.`. An instance's status is `running`, `idle`,
  `stopped` (the user cancelled its run: only the user may start its next) or
  `closed` (`INSTANCE_STATUSES` and `InstanceRecord`, exported from
  `agentic_cli.workflow.agents`; `agent_runs.instances(ref)`,
  `instance(ref, id)` and `next_run(ref, id, parent_run=)`, provisional), kept
  from the runs' events: a run's end says the status it leaves its instance in
  (`metadata["instance_status"]`; `WorkflowEvent.agent_run(instance_status=)`,
  and a first run's start its instance's `inherit_context` and
  `continuable`), and `EventType.AGENT_INSTANCE`
  (`WorkflowEvent.agent_instance(ref, status, reason=)`) a change without a
  run, which the CLI shows nothing of. `AgentConfig.continuable` (default
  True; the agent YAML's `continuable`) set to False makes a type one-shot:
  its instance is closed when its run ends; `validate_agent_graph` refuses a
  value that is not True or False, and False on the root.
  `SubAgentPolicy.max_open` (20) is how many instances a conversation keeps
  open (`idle` or `stopped`): past it, as a run ends, the oldest idle one (by
  its last run's end) is closed. The delegations' `close(ref, instance,
  reason=)` closes an idle or stopped instance and its descendants. On ADK a
  follow-up runs on its instance's child session, the calls an earlier run
  left open there answered first, and the caller's outside-content mark
  passed when the session has none; on Deep Agents each instance's
  transcript is a checkpointer thread of its own (`[app, user, session,
  "<instance>"]`), which its follow-ups continue, the calls an earlier run
  left open answered as its next run starts: from the record when one
  returned, with what stopped the run when it was stopped (the user, its
  parent, a limit), `INTERRUPTED` after a crash. A model switch keeps the
  instances, their transcripts and their
  records.
- **`SubAgentPolicy` and `AgentLimits`: an app's sub-agent policy and a
  run's limits, enforced on both backends** (`agentic_cli.workflow`, and
  `agentic_cli.workflow.agents` with `DEFAULT_LIMITS`). Frozen dataclasses.
  `SubAgentPolicy` holds an app's numbers for its sub-agents: `max_active`
  (4: at most that many runs of a conversation work at once, at any depth;
  a run past them waits `queued` for a free working slot, the time it waits
  not counted against its `timeout`, and a run that waits on its children
  or on the user (a question, a permission prompt) lends its slot
  meanwhile, taking one back after ahead of the runs that have not
  started, so nested delegations never deadlock (a prompt no one can be
  shown lends nothing: `BaseWorkflowManager.can_request_user_input()`, an
  input callback set for the turn, which has not ended); a tool that puts
  `asyncio.wait_for` or `asyncio.timeout` around a question
  (`request_user_input`) and goes on when it fires has its run take its
  slot back once the tool's task goes on from the cancel (at once when one
  is free, else ahead of the runs that have not started, the run working on
  meanwhile) and say `running` again, while a cancel that stops the run
  takes nothing back (`SlotPool.lent(on_resume=)`, provisional, is told when
  it goes on); a question a tool runs in a task of its own that its timeout
  cancels is taken for a stop: that run works on without its slot, still
  saying `input_required`, until it ends or asks again; `task`'s
  description says "At most 4 sub-agents work at once; more calls in one
  response wait for a free slot."; provisional:
  `agentic_cli.workflow.agents.slots.SlotPool`, the manager's delegations'
  `slots(conversation)`),
  `max_runs_per_turn` (20: a turn starts at most that many runs, at any
  depth; a `task` call past it starts no run, and its caller reads
  `{"success": false, "error": "This turn has already started 20 sub-agent
  runs, the most one turn may start. Answer with what you have."}`;
  `task`'s description says "At most 20 runs per turn."), `max_open` (20:
  a conversation keeps at most that many sub-agent instances open between
  their runs; past it the oldest idle one is closed), `background_by_default`,
  `background_per_call` and `max_background` (False, False and 4: see
  **Background sub-agent runs…**) and `limits`,
  every run's `AgentLimits` (`DEFAULT_LIMITS`,
  `AgentLimits(max_model_calls=100)`, unless the app sets its own). A
  policy's own `limits` replace `DEFAULT_LIMITS` whole:
  `SubAgentPolicy(limits=AgentLimits(timeout=60))` has no model-call limit,
  while `AgentLimits(timeout=60).over(DEFAULT_LIMITS)` keeps the 100 calls.
  `AgentLimits` holds a run's `max_model_calls`, `timeout` (seconds) and
  `max_tokens` (input plus output, as the usage ledger counts them), each
  None for no limit of its own, and `over(base)` lays one over another
  field by field: a field left None takes the base's. So an agent type's
  field left None keeps the policy's limit, and a type may set its own,
  higher or lower, but cannot remove a limit the policy sets. Each is
  enforced: a run's last allowed model call is told to answer now with
  what it has (its tools still listed, since Claude refuses tool calls in
  a request that defines no tools; any call that answer makes is dropped,
  never run), and the run completes with `"partial": true`, `"error":
  "step limit reached"`; a run past its `timeout`, counted from when it
  starts, is cancelled (`"status": "cancelled"`, `"cancelled_by":
  "limit"`, `"error": "time limit reached"`), the text it wrote so far its
  partial result, and a question or permission prompt it waited at is
  withdrawn; a model call that takes a run past its `max_tokens` (checked
  after each of its model calls, against the run's total as its usage
  record counts it: its own calls, its tools' side calls such as
  web_fetch's summary, and Deep Agents' summaries of its conversation) and
  asks for tools is its last, its calls dropped, and the run is cancelled
  likewise (`"token limit reached"`), that answer's text its result, while
  one that asks for none ends the run as it would, completed, its result
  whole (a model that reports no usage counts none of its own). A run's
  cancel, by a limit as by its parent or the user (`RunControl.cancel`),
  stops it also when it comes while the run's own task goes through a brief
  cancel of its own work (an `asyncio.timeout`, `asyncio.wait_for` or anyio
  cancel scope about to withdraw its cancel): `RunControl.cancel` makes no
  cancel of a task already being cancelled, so as never to cut short the
  turn's Ctrl+C unwinding the run, and makes it once the task works on with
  no cancel left, looked for after the step that took the other, then every
  50 ms (`agentic_cli.workflow.agents.control.REARM_EVERY`); never while the
  turn unwinds the run, nor once its work has ended (`finish`). A tool runs
  in a task of its own on both backends, so a tool's own timeout never hides
  one.
  Construction refuses, with a `ValueError` naming the field, a limit that
  is not a positive int (a timeout: a positive, finite number; `True` and
  `False` are no numbers here) and a policy whose `limits` is not an
  `AgentLimits`.
- **`AgentConfig.brief_required` and `AgentConfig.limits`.**
  `brief_required` (default `("objective",)`) names the brief fields the
  agent asks a delegation to fill: `objective`, `deliverable`,
  `constraints`, `known`, `done_when` or `title` (a brief always has its
  title and its objective); `limits` (default None) is the agent's own
  `AgentLimits`, over the policy's field by field: its runs work under
  them. Both come after `inherit_context`, so a positional
  `AgentConfig(...)` still binds, and the framework's agent YAML takes
  them: `brief_required: [objective, deliverable]`, `limits:
  {max_model_calls: 30, timeout: 600, max_tokens: 200000}` (each limit
  read as written, so `true` or `'30'` is refused, as is a key that is no
  limit). `validate_agent_graph` raises
  `AgentGraphError` for a `brief_required` that is not a tuple or list of
  those names, a `limits` that is not an `AgentLimits`, and either set on
  the root, which is never delegated to. A delegation's brief is read
  against it: a `task` call that leaves a required field empty starts no
  run, and its caller reads which ("The brief for 'researcher' is missing:
  deliverable.").
- **`subagents=`: the sub-agent policy, given to the app, a manager or the
  factory.** `BaseCLIApp`, `BaseWorkflowManager` (the ADK, Deep Agents and
  LangGraph managers pass it on) and `create_workflow_manager_from_settings`
  take `subagents=` (keyword; a `SubAgentPolicy`, None for
  `SubAgentPolicy()`). A manager keeps it for its life, a model switch
  included: `BaseWorkflowManager.subagent_policy` (read-only, provisional).
  Every manager an app builds gets the app's (`WorkflowController(subagents=)`),
  a conversation's on another backend included. Anything else is a
  `TypeError` where it is passed: the factory's before any backend is
  imported, the app's before it builds anything. LangGraph's delegation
  does not read it.
- **One sub-agent run can be cancelled alone, and steered** (provisional:
  `agentic_cli.workflow.agents.control.RunControl`, and the manager's
  delegations' `control(run)` and `cancel(run_id, by=, error=)`). Each run
  works under a `RunControl`: `cancel(by=, error=)` stops the run alone
  (`by` its parent, the user or a limit) while its siblings and the turn go
  on, and its parent reads `{"status": "cancelled", "cancelled_by": ...,
  "error": ..., "partial": <it wrote any text>, "result": "<what it wrote
  so far>"}`; the run's record and its `AGENT_RUN` end say who cancelled it
  (`cancelled_by`). A run working below a run cancelled so (one it
  started, at any depth) ends `cancelled`, `cancelled_by: "parent"`,
  `error: "its parent's run was stopped"`, its instance idle. A call a
  stopped run left says what stopped it, on both backends: one at its
  permission prompt `Not run: its parent stopped the run before this call
  ran.` (or `its time limit`, `its token limit`), the user's stop `Not run:
  the user cancelled it.`; one that was running `Interrupted: its parent
  stopped the run before this call finished; it may have partly run. Check
  before running it again.` (`interrupts.interrupted_by`, `INTERRUPTED_BY`),
  the user's stop `Interrupted by the user before it finished; …`. Ctrl+C
  still stops the whole turn, every run
  `interrupted`. `steer(message)` gives a working run a message, added
  after its last message, as the user's, before its next model call, where
  it stays (ADK: in its child session). A message given to a running
  sub-agent reaches that run: if the run's work had ended when it came (it
  came during the model call that gave the run's answer), the run goes on
  with it, one model call more, and again while messages come, as the same
  run (its id, its record, its limits and time limit), its result each
  answer it ended with, in order, a blank line between, its outcome its
  last answer's (a backend's `_run_agent` asks
  `RunControl.finish_or_go_on()` as the run's stream ends with an answer:
  it either finishes the run or says it goes on; `joined_answers`). A
  steered message is never lost: one a run takes no model call for (the run
  was stopped or failed, or the message came during its last allowed call
  or once it was over its token budget), or one the run was stopped before
  it stored, goes to the instance's next run, which takes it at its first
  model call, after its own message; a message sent once the run's work has
  ended (`message_agent`, a line typed in the agent view) starts that next
  run with it instead; a closed instance's are dropped (logged). ADK counts
  each one stored as its child session's append returns, Deep Agents once
  the model call after it holds it. A sub-agent's dialog is withdrawn when
  its run is stopped, and the turn goes on with its events box.
- **A sub-agent's questions and permission prompts name it, on both
  backends.** `UserInputRequest.run` is the sub-agent run that asks (a
  `RunRef`; None for the root's own), filled by `request_user_input` from
  `get_active_run()` when the caller left it None, so both permission gates
  and `ask_clarification` are covered. A sub-agent's permission prompt opens
  ``researcher-2 (researcher, run 1) wants to use `write_file`:``
  (`build_request(run=)`, which the engine passes; the root's still opens
  ``Tool `write_file` wants:``), and the CLI titles its dialog
  `researcher-2 · Permission`, and a question's `researcher-2 asks`, its
  text opening `researcher-2 (researcher, run 1) asks:`; the root's dialogs
  are as they were. `run_label(ref)` (`agentic_cli.workflow.agents`) is that
  name, and `is_permission_request(request)`
  (`agentic_cli.workflow.permissions.prompt`) tells a permission prompt from
  a question. Grants stay shared by every agent, and only a rule or the
  user's answer in the dialog approves: a brief, a tool result or a message
  saying the user approved changes nothing, and a sub-agent's question goes
  to the user, never to its parent (contract-tested on both backends).
- **`/agents`: the conversation's sub-agents.** A picker of the open
  conversation's sub-agent instances, each followed by the ones it started:
  id, type, status (`running`, `idle`, `stopped`, `closed`) and title; Enter
  opens the view of the one picked (`/agent <id>`). `/agents <id>` shows one
  instance (`researcher-2`: every run of it, its first and each follow-up) or
  run (`researcher-2#1`):
  its type, parent and title, then each run's status (`running`, `queued`
  waiting for a free working slot, `needs you` waiting on the user,
  `completed`, `completed (partial)` for an answer cut at its output limit,
  `refused`, `failed`, `cancelled`, `interrupted`) and time, the other fields
  of its brief (a follow-up's message), the first lines of its result, its
  error and its tokens by model (from the usage ledger, so a run still going
  shows what it has used so far). The runs are the conversation's records, kept
  beside it in its store and loaded with it, so a conversation resumed from
  an earlier run of the app lists its runs, each with the tokens its record
  keeps. During a turn each line of the events
  box names the sub-agent run at work (`researcher-2 › Calling: web_fetch`),
  as its tool results in the transcript do; the main agent's lines are
  unchanged.
- **Token usage by run and agent, on both backends.** Every model call the
  framework makes is one `LLM_USAGE`, side calls included (`generate_simple`:
  web_fetch's and the knowledge base's summaries, `purpose` `tool`; the memory
  proposals as a conversation ends, `memory_extraction`; an app's own,
  `side_call`, or what its caller names with `workflow.usage.side_call`), of
  the run it is made in (`WorkflowEvent.run`). Each is recorded in its
  conversation's ledger (`workflow/usage.py`'s `UsageLedger`;
  `BaseWorkflowManager.usage`, the open conversation's, and `usage_of`, both
  provisional; in memory for the manager's life: a backend switch builds a
  new manager, and the rows before it do not follow; each run's totals by
  model are kept with its record, beside the conversation):
  a row per call (run, agent, purpose, model, input, output, cached,
  cache-write and thinking tokens, latency, the turn as the manager counts
  them, a `cost` None until prices are known), and totals by run, agent,
  model, purpose and turn. Every call is timed, on both backends (ADK: from
  its request to its answer, `workflow/adk/call_clock.py`; Deep Agents: the
  turn's run callback; a side call around its own request), its
  `LLM_USAGE`'s `latency_ms`. A sub-agent run's `AGENT_RUN` end carries
  what it used, by model (`metadata["usage"]`), as its record does
  (`RunRecord.usage`), a run a stopped turn leaves open too. `/status` shows
  the tokens by agent: the main agent, each sub-agent with its runs, the side
  calls by purpose. The status bar's `ctx` is the main agent's: no side call
  moves it.
- **A job records the sub-agent that started it.** `JobRecord.started_by`
  is the instance id of the sub-agent run whose call submitted the job
  (`researcher-2`; `get_active_run()` at submit), None for the root's and
  for a record written before it; it is saved in `meta.json`. The notice
  that tells the root a finished job names that sub-agent: "A background
  job researcher-2 started has finished. Tell the user what it means."
  (`tools/jobs/resume.py`: `job_notice_ask`, `JOB_NOTICE_ASK_FOR`); the
  root's own job keeps `JOB_NOTICE_ASK`.
- **Sub-agent runs have an identity, on both backends.** Every
  `WorkflowEvent` an agent wrote names its run (`WorkflowEvent.run`, a frozen
  `RunRef`: the agent, its instance `<agent>-<n>` and run `<instance>#<n>`
  within the conversation, the parent's run and the depth; the root's own
  work is `root_run(<root>)`, instance `root`, no run; the manager's own
  events, a failed turn's `ERROR`, name none), so two parallel runs of one
  sub-agent, and a run two levels down, are told apart. ADK's `TOOL_CALL`
  and `TOOL_RESULT` carry `tool_call_id`, as Deep Agents' did. A sub-agent
  run's start and end are an event of their own, `EventType.AGENT_RUN`
  (`WorkflowEvent.agent_run`; `metadata["status"]` `started`, with its
  brief's title, the brief's filled fields (`brief`), who started it
  (`started_by`: `agent:<instance>`, `agent:root` for the main agent) and
  how it runs (`mode`: `blocking`, its caller waiting for it, or
  `background`, the main agent's call having returned a start result at
  once), then, while
  it works, `queued` (waiting for a free working slot: to start, or to
  take its own back once the user has answered while another run works in
  it), `running` (once it has one) and `input_required` (waiting on the
  user), then `completed` (`partial` for an answer cut at its output
  limit), `refused`, `failed`, `cancelled` (by its parent, the user or a
  limit: `cancelled_by`) or `interrupted`, with the first 200
  characters of its result; a run fails when it cannot finish (a model
  call of its fails, its request no longer fits its model's window, or, on
  ADK, its model's last reply has nothing in it and ends for a reason that
  is none of stop, a refusal or the output limit, such as a malformed
  function call: `<model> returned no answer`; a refused or blocked reply
  ends the run `refused`, an empty one cut at the output limit `completed`
  and `partial`, and a run whose model wrote no text at all completes, its
  result empty), and the
  sub-agent's answer is never read for success, so an answer that is JSON
  saying it failed completes), the same on both backends: the framework
  starts and ends every run (`workflow/agents/delegate.py`), each at its own
  end, so of two parallel delegations the faster ends first. Each
  manager records its runs by conversation (`BaseWorkflowManager.agent_runs`,
  provisional: `records(ref)`, `record(ref, id)`, `number_from(ref, counts)`
  to number a conversation's instances past the ones its store keeps; a
  record has the brief,
  `started_by`, `mode` and, for a cancelled run, `cancelled_by`, and its
  status is `running`, `queued` or `input_required` while it works); a run a
  stopped or failed turn leaves open is recorded `interrupted`.
  `get_active_run()` (exported
  from `agentic_cli.workflow` with `RunRef` and `root_run`) is the sub-agent
  run at work, None in the root's own: a sub-agent's
  tools, permission checks and questions see it. A consumer that does not
  know `AGENT_RUN` ignores it; the CLI's events box says when a run waits
  for a slot or for the user.

- **A backend's conversations, read without its manager:
  `agentic_cli.workflow.session_readers`.** `await
  open_session_reader(backend, settings, store=None)` opens a
  `SessionReader` over the conversations a backend keeps for the settings'
  app and user (`list(limit=None)`, `info(id)`, `exists(id)`, `delete(id)`,
  `aclose()`, or `async with`), each row naming its backend
  (`SessionInfo.backend`). It reads with the backend's own session code over
  its store (ADK's session service, Deep Agents' checkpointer and session
  index) and builds no agent, resolves no model, builds no service, and
  writes into no store that is not yet its backend's: none is made where
  none was, and a database without the backend's tables (a `sqlite_uri` file
  the other backend or a team uses, a Postgres database it never ran on),
  looked at read-only, reads as empty, its tables and journal mode left as
  they are. The module is imported on a worker thread (Deep Agents' not at
  all while its sqlite file is not made). None
  for the memory store (its conversations live in the manager that made
  them) and for LangGraph; a backend whose extra is not installed raises
  `ImportError` with the install hint. `reader_backends()` names the
  backends that have one. The CLI reads every installed backend's
  conversations through them (see **`/resume [<id>]`…**).

- **A manager's services can move to a manager of the other backend.**
  `loan = old.lend_services()`, then `await
  new.initialize_services(services=loan)` (the new manager publishes them and
  builds only what they lack), then `await old.give_services(loan)`: the new
  manager owns them from then on, and `old.cleanup()` closes none of them.
  The permission engine with the run's session grants, the sandbox kernels,
  the job manager and its in-process jobs, the knowledge bases, the embedding
  model and the memory store stay the same objects; the engine's prompts and
  per-call say (`PermissionEngine.set_workflow`) and the knowledge base's
  summarizer (`KnowledgeBaseManager.summarizer`, now settable) move to the new
  manager. Until they are given the old manager owns them: a new manager that
  fails to initialize, is cancelled while it does, or is cleaned up closes
  none of them, and the old one keeps working with them. A manager that holds
  services it does not own runs no turn (`RuntimeError`): the new one before
  the give, the old one after it until its release. `ServiceLoan` is in
  `agentic_cli.workflow.services`. The CLI's
  `WorkflowController.switch_backend` hands them over so (lend, start, give,
  publish the new manager at once, release the old one): a conversation
  started or opened on another backend keeps the run's services, and a
  failed start or give leaves the old manager with them; one a failed model
  switch kept, with the workflow down, lends them to the next build there.

- **`JobManager.snapshot()`, `JobManager.release_resume(job_id)` and
  `JobRecord.awaiting_resume`.** `snapshot()` returns the jobs a manager
  holds as it last read them, taking no lock, so a caller on the event loop
  never waits for another CLI; a job's state there may be a tick old.
  `release_resume()`, the counterpart of `begin_resume()`, hands back a
  delivery claim nothing was delivered under (`RESUMING` → `PENDING`): only
  the process holding the claim may, and anything else raises
  `ResumeStateError`, as `complete_resume()` does. `awaiting_resume` says
  of one record what `JobManager.awaiting_resume()` returns: finished,
  flagged `resume_on_complete`, its delivery still `PENDING`.

- **An example of agents defined in YAML, and a README section on the format.**
  `examples/yaml_agents/` is a runnable app whose coordinator and researcher
  are declared in `agents.yaml`: their prompts are read from `prompts/` through
  `instruction_file` (relative to the YAML file), the researcher's `word_count`
  tool is named by its registered name, and `app.py` loads the file with
  `load_agents_from_yaml`. The README's "Defining agents in YAML" describes the
  fields, how a tool is named (a registered name, or a dotted path to a
  registered function), `create_workflow_manager_from_yaml`, and that a dotted
  path imports its module, so only YAML you trust should be loaded.

- **An agent's tool the registry did not issue is named at startup.** The
  permission gate denies every call to a tool in `AgentConfig.tools` that
  `@register_tool` did not issue, and an app learned it only from the model's
  refusals. Building the agents now logs one `tool_not_registered` warning per
  agent and tool (shown above the prompt in the CLI), naming both: a plain
  callable, an ADK `FunctionTool` or LangChain `StructuredTool` (a `@tool`)
  wrapping an unregistered function, or an app's own tool class. ADK's own
  tool objects are not named: a built-in such as `GoogleSearchTool` runs
  inside the model and never reaches the gate.

- **`/memory`, to review what memory holds.** `/memory` lists both scopes,
  newest first (date, scope, type, source, description, id), with the
  proposals waiting and a row for any file the store cannot use; choosing one
  shows it, with its file to edit, Delete (restorable for 30 days) and
  History. `/memory <id>` opens one directly. `/memory history` lists the last
  30 days of changes and deletions and restores any version (the current one
  is kept, so a restore can be undone). `/memory inbox` steps through the
  proposals the end of a conversation filed: Accept, Discard or Skip, an
  update shown beside the memory it changes, and a warning when its
  conversation read outside content. `/memory stale` lists memories not
  updated for 90 days. The app says how many proposals wait at startup and
  after `/new` or `/resume`, and prints a line for each memory the model
  saves, updates or deletes. Enter in a `/memory` dialog presses the harmless
  button (Close, or Skip in the inbox), and Delete removes only the memory as
  it was shown: one changed or removed since says so. A file the store cannot
  use, a proposal's too, is listed in the Problems row. An app's own `memory`
  command still replaces the built-in.

- **The main agent gets an index of saved memories at the start of each
  conversation.** Memory reached the model only when it thought to search, and
  it rarely did. Each conversation's main agent now gets a short index, one
  line per memory (its id, date, type and description, newest first, project
  memories first), framed as notes that may be outdated and are not
  instructions, with `read_memory(id)` for the full text. It is taken once per
  conversation and never stored in it: it stays the same for the
  conversation's life (so the prompt cache holds), a summary cannot drop it,
  `/resume`, `/compact` and any summary take a new one, and sub-agents get
  none. On ADK it is the first user content (the fit guard never drops it and
  folds it into the first user text; the overflow retry keeps it), on Deep
  Agents the first text of the first human message (the summarization counts
  it). A manager holds it as a `MemoryIndex`
  (`agentic_cli.workflow.memory_index`), and a backend or a subclass reaches
  it through the manager's `_memory_index_now`, `_memory_index_cached`,
  `_forget_memory_index` and `_memory_index_cap`. Settings:
  `memory_index_enabled` (default on) and
  `memory_index_max_bytes` (25,000, 1,000 to 100,000; at most 200 lines, and
  never more than a tenth of the main agent's input budget, so a model with a
  small window gets a shorter index). An app without memory tools is
  unchanged.
- **`arxiv_max_pdf_bytes`** (default 50 MB, at most 500 MB): the largest paper
  PDF `ingest_arxiv_paper` downloads (`web_fetch` keeps
  `webfetch_max_pdf_bytes`, 5 MB). A project's settings file may set it,
  within those bounds. `ContentFetcher.fetch(max_pdf_bytes=)` gives one call
  its own PDF limit; such a call neither reads nor fills the fetcher's cache.
- **`convert_document(links=, metadata=, main_text=)`**: keyword options whose
  defaults keep the knowledge base's conversion. `links=True` keeps an HTML
  page's link URLs, `metadata=False` skips trafilatura's metadata pass (most
  of its time on a large page), and `main_text=False` converts the whole page
  with html2text; `web_fetch` uses all three.
- **`agentic_cli.models`** (provisional: its names and signatures may change
  in 0.7.x) holds what agentic-cli knows about models, as data and logic with
  no provider SDK. It parses model references (`provider:model`, split on the
  first colon so `openrouter:vendor/model:free` keeps its `:free`; a bare
  `gemini-…`, `claude-…`, `gpt-…` or `o<digit>…` id still names its provider;
  any other bare name is a role such as `fast`, and a role name has no digits,
  so a bare `qwen3-32b` is an error that asks for its provider), builds the
  three built-in providers (Google, Anthropic, OpenAI) and the configured ones
  (`build_providers`, from `ProviderSpec`s), describes a model as a
  `ModelRecord` and what a `models` entry says about it as a `ModelEntry`,
  and ships a table of model families and numbers (`load_table()`; per-model
  numbers from the LangChain partner packages' bundled profiles, models.dev
  data). `RoleMap` maps the `default`, `fast` and `strong` roles (and an
  app's own) to models, and `resolve_model` decides one agent's model,
  thinking value, `max_tokens` and sampling settings. `ModelCatalog` merges
  the `models` entries, live model listings and the shipped table into one
  record per model, decides which ids a provider rejects, which providers are
  in use (only those are listed), and the list the model pickers offer
  (`offered`), searches the full listings (`search`), and caches the listings
  (see Changed). The workflow resolves every agent's model through it, and
  each backend builds every agent's model from the result (the next two
  entries).
- **The ADK backend runs every provider.** It builds each agent's model as an
  instance of its own, with
  `workflow.adk.model_factory.build_adk_model(resolved, settings=..., app_name=...)`.
  The result is an `AdkModel`: the model, the agent's
  `generate_content_config` and its thinking planner. Gemini runs on ADK's
  `Gemini`, Claude on ADK's `AnthropicLlm`, and GPT on ADK's
  `OpenAIResponsesLlm` (the Responses API, with `store=False`). The
  configured providers (`model_providers`: OpenRouter and OpenAI-compatible
  hosts) run on the new
  `workflow.adk.openai_compatible.OpenAICompatibleLlm`, which does two
  things ADK's own class does not. It shows the model's reasoning text in
  the thinking box, and it sends the provider's reasoning parameter: an
  `openrouter` provider's `reasoning.effort`, or, on another configured
  provider, `chat_template_kwargs.enable_thinking` or `reasoning_effort`, as
  the model's `models` entry says. One agent tree can mix providers, and a
  per-agent native thinking level (`xhigh`, `max`, `minimal`) runs on ADK.
- **The LangGraph backend runs every provider too**, through a LangChain
  adapter that the Deep Agents backend shares (see below):
  `workflow.langchain_models.build_chat_model(resolved, settings=..., app_name=...)`
  builds an agent's model as a LangChain chat model.
  - Gemini runs on `ChatGoogleGenerativeAI` and Claude on `ChatAnthropic`.
  - GPT runs on `ChatOpenAI` on the Responses API, with `store=False` and its
    encrypted reasoning sent back, so the reasoning carries across tool
    calls without being stored.
  - An `openrouter` provider's models run on `ChatOpenRouter`, which sends
    OpenRouter's `reasoning_details` back with the next request.
  - Another configured provider's models run on the new
    `workflow.langchain_models.OpenAICompatibleChat`, which keeps the reasoning
    text such servers send and `ChatOpenAI` drops.

  Each model gets a `profile` from its record
  (`langchain_models.profile_for(record)`): context window, max output,
  tools, image input and the thinking levels. Whatever reads a profile (Deep
  Agents' summarization, for one) sees the catalog's numbers, a small vLLM
  window included. The OpenAI-compatible wire details both adapters send
  (timeouts, the placeholder key, an `openrouter` provider's headers, the
  reasoning parameter) live in `workflow.model_wire`, so an agent sends the same
  parameters on any backend. One LangGraph agent tree can mix providers,
  and a per-agent native thinking level runs on LangGraph as on ADK.
- **Model settings**: `openai_api_key` (`OPENAI_API_KEY`), a secret like
  the other keys (never saved, kept out of `repr`, and not exported to the
  process environment); `model_providers`, every provider but Google,
  Anthropic and OpenAI, by name; `models`, the list the model pickers offer;
  and `model_roles`, a model per role (an agent may name a role,
  `AgentConfig(model="fast")`). `workflow.model_services` turns these
  settings into the package's arguments, and builds the catalog
  (`build_catalog`).
  - A `model_providers` entry is an OpenAI-compatible host (Together,
    Fireworks, a local vLLM: `kind: openai_compatible`, the default) or
    OpenRouter (`kind: openrouter`, under any name: OpenRouter's listing,
    attribution headers and `reasoning.effort`), with its `base_url`, the
    variable holding its key (`api_key_env`; without one the client sends
    the placeholder key `EMPTY`), and `list_models` (`false`: never listed,
    any id accepted). No other provider is built in: an app ships
    OpenRouter's entry, or a user adds it (the research demo leaves it to
    the user). The key is read from the environment, then from the app's
    user-level env files (each `env_file` that is absolute, such as
    `~/.research_demo/.env`), never from a cwd `.env`; a model on a provider
    whose variable is not set fails at startup, naming the variable and
    where it is read, rather than with a bare 401. `model_providers` is
    user-only: it holds the addresses a key is sent to, so a project
    `./.<app>/settings.json` or a cwd `.env` that sets it is ignored with a
    warning.
  - `models` maps a `provider:model` reference to what is known about the
    model (`ModelEntry`): `context_window`, `max_output`, `tools`,
    `image_input`, and for a configured provider's model `thinking`
    (`none`, `chat_template` or `effort`), `effort_levels` and
    `reasoning_text`. A field it sets wins over the listing and the table.
    A bare model id as a key, or a thinking field on a Google, Anthropic or
    OpenAI model, fails when settings load.
  - An app ships its providers and its list by overriding the two fields'
    defaults in its settings class. The user file, the project file (for
    `models` only) and the environment add entries, or override an entry's
    fields one by one, in that order; nothing removes one. No save writes
    either (`settings_persistence.HAND_EDITED_KEYS`), so the app's entries
    are never copied into a user's or a project's file, and `/settings`
    shows neither. `models` and `model_roles` are project-settable: they
    only choose among the providers the app and the user defined.
- **Earlier reasoning stays out of later requests on the configured
  providers' models.** `OpenAICompatibleLlm` leaves a model's thoughts out
  of what it sends, where ADK's own conversion would replay each one to the
  model as answer text ("Thought: …") on every later turn and tool step. The
  session keeps them.
- **`BaseWorkflowManager.catalog`**, the `ModelCatalog` the manager loaded
  (None before it initializes): `catalog.offered()` (the `models` entries
  and the models the settings and the agents name; the pickers add the
  roles' models, `model_services.role_models`), `catalog.not_offered()`,
  `catalog.records("google")`,
  `catalog.record(ModelRef("google", "gemini-2.5-flash"))`,
  `catalog.status()`, `await catalog.search(text)` and
  `await catalog.refresh()`.
- **`BaseWorkflowManager.agent_models`**, each agent's `ResolvedModel` by
  agent name (read-only; empty before the manager initializes).
- **A `/settings` switch to another provider's model says what it costs.**
  One system line per switch names the agents and both models: the
  conversation is kept, but the earlier reasoning from the old provider is
  not sent to the new model (no backend sends one provider's reasoning
  to another), and the prompt cache starts over. A switch within one
  provider loses neither and stays silent.
- **`/models`** shows the list the model pickers offer: per model, the
  context window, max output, thinking mechanism and levels, tools, cache
  mechanism, where each value came from (`config`, `listing`, `table`,
  `default`), and the roles that use it; then each model the settings name that
  the list leaves out (a `models` entry, or the model of `default_model`, a role
  or an agent), with why ("no key: set TOGETHER_API_KEY", "provider 'together'
  is not defined in model_providers", "not served by together"); then a row
  per provider in use: whether it has a key (or needs none), whether its
  listing is fresh, stale, failed or not tried, when it was fetched, how many
  models it shows (its listing holds more), and the last error. `/models
  <text>` searches the full listing of every provider that can be called,
  ignoring case, by reference, and marks the models already in the list: how
  to find an exact id to add to `models` (a provider not in use is listed the
  first time it is searched). `/models refresh` lists every provider in use
  or searched again now and reports whose models changed and which listings
  failed. Before the workflow is initialized it reads the model cache, and
  lists what a start would wait on. It never shows a key.
- **A Deep Agents orchestrator: `orchestrator="deepagents"`**, installed by
  the new `deepagents` extra (`pip install 'agentic-cli[deepagents]'`; it
  installs beside `langgraph`, and its LangChain packages are the
  `langgraph` extra's, with the same effects on `anthropic`, `openai` and
  `pydantic`; see Changed). `DeepAgentsWorkflowManager`
  (`agentic_cli.workflow.deepagents`, also exported from `agentic_cli` and
  `agentic_cli.workflow`) builds each `AgentConfig` as a LangChain
  `create_agent` graph with selected Deep Agents middleware, on the agent's
  own model, tools and prompt, under the framework's permission engine; Deep
  Agents' file tools, `write_todos` and harness profiles are not used. It
  replaces the LangGraph backend, which is deprecated (see Deprecated). ADK
  stays the default. Without the extra, the orchestrator raises
  `ImportError` with that install hint. MCP tools, raw LLM logging, Agent
  Skills and job resume run on it too (the entries below), and
  `examples/hello_deepagents.py` is the hello example on it.
  - **Delegation.** A coordinator delegates through the framework's `task`
    tool, as on ADK (see Changed: **One `task` tool on both backends…**):
    each sub-agent's graph is built on its own and runs apart from its
    coordinator's stream, in a task of its own, from the task message, and
    for one with
    `inherit_context=True` the conversation too (see
    `AgentConfig.inherit_context`); its last text is the envelope's result,
    and its own text shows as activity, not as the reply. Two sub-agents may
    run at once.
  - **Tools.** Every tool call, in every agent, passes the permission gate,
    which identifies the tool by the object the registry issued and asks
    through the input callback, sub-agents' calls included. A tool that
    raises fails its call with `{"success": false, "error": "<tool> failed:
    <Type>: <message>"}`, as on ADK, and the turn goes on. A sync tool runs
    on LangChain's executor thread, where the service registry, the active
    turn and the input callback are visible. A parameter named
    `tool_context` is hidden from the model and passed `None`, so a tool
    written for ADK loads unchanged.
  - **Events.** One per finished message, as on ADK, each with
    `metadata["agent"]`. `LLM_USAGE` names that agent's own model and
    carries cache reads and writes and thinking tokens, and `TASK_PROGRESS`
    comes in the same step as the `save_tasks` call. A model call inside a
    tool (the `generate_simple` summaries) never shows as text. A turn that
    fails (a provider error, a context overflow) ends with one `ERROR`, as on
    ADK (`rate_limited`, `error_type`); the next turn continues after the
    user's message, and a tool call that a cancelled or failed turn left
    open is answered first, so the provider accepts the request.
  - **Sessions.** Each conversation is the thread of its whole
    `(app_name, user_id, session_id)`, so two users, or two apps sharing a
    database, never share a conversation through one session id.
    `session_store` picks the checkpointer: sqlite (the default) in
    `{workspace}/sessions/checkpoints.db`, next to ADK's `sessions.db` and,
    as it is, owner-only (`sqlite_uri` may point ADK and Deep Agents at one
    file: their tables do not collide), Postgres at `postgres_uri`, or
    memory. Each agent's messages are Deep Agents' delta channel
    (`AgentCliState` subclasses `deepagents.DeepAgentState`): a checkpoint
    stores the messages its step added, a full copy every 50 updates, so a
    conversation's checkpoints grow with its length, not its square (40
    turns of 1,000-character prompts and answers: about 0.3 MB, where whole
    copies took 8 MB), and the session hooks, a reader's too, read messages
    through a graph of that state over the checkpointer, which puts them
    together; a conversation stored with whole copies reads and continues
    as before. Every session hook takes `user_id`. `list_sessions` gives each
    conversation's row (`SessionInfo`, below) from its newest checkpoint,
    `delete_session` also removes the sub-agents' checkpoints and returns
    False for an unknown id, and `recent_messages` is the user's and the
    assistant's text.
  - **Lifecycle, as on ADK** (the base's: see Changed). A cleanup or a model
    switch waits for the running turn. A failed initialization closes the
    checkpointer it opened. A model switch
    (`reinitialize(preserve_sessions=True)`) keeps the same checkpointer and
    connection, also when it fails, so a retry continues the conversation. A
    release closes the services, then the agents' MCP sessions, the
    checkpointer's connection and the model catalog, under a shield: a
    Ctrl+C during a model switch stops only the wait, and everything still
    closes once.
  - **Context.** Deep Agents' summarization runs in every agent, on its own
    model, at the point both backends share (see Changed): the smaller of
    85% of the model's input budget (0.95 of its context window, less its
    `max_tokens`) and 200,000 tokens, keeping the newest 12% of that word
    for word. A request the provider refuses as too long is summarized and
    retried once, whichever way the provider says it (Gemini's wording and
    Claude's 413 included, which Deep Agents alone does not recognize), and
    so is a summary request refused as too long: it is sent once more with
    the middle of the conversation left out (LangChain's retry), on
    OpenRouter and an OpenAI-compatible server too, whose refusals no
    LangChain package recognizes (`OverflowMapped` maps the summary model's
    errors through the same table, inside its retry, so OpenRouter's is no
    longer sent three times first); a
    conversation that still does not fit ends the turn with one `ERROR`,
    `error_code` `CONTEXT_OVERFLOW`: "This conversation no longer fits
    <model>'s context window. Use /compact or /new." (a sub-agent's fails
    only its run, as on ADK: the user is warned "<agent>: the request no
    longer fits <model>'s context window.", `CONTEXT_OVERFLOW`, and its
    parent reads those words as the run's error). The checkpoint
    keeps every message. Each summary is a `CONTEXT_TRIMMED` event
    (`source="summarization"`) with the summary call's own `LLM_USAGE`
    (`purpose="summarization"`), which the status bar adds to the totals
    but does not take as the context size. A sub-agent's `LLM_USAGE`
    (`purpose="subagent"`) counts the same way: its prompt is its brief.
    On Claude, with
    `prompt_caching_enabled`, the system prompt, the last tool and the
    conversation are cached for 5 minutes, as on ADK. After a model switch
    no model is sent another provider's reasoning.

  Sessions saved by the LangGraph backend do not carry over: they stay in
  `{workspace}/checkpoints.db`, untouched, and switching the orchestrator
  starts a new conversation, as it always has.
- **`task` is a reserved tool name**: the framework declares it for its
  delegation tool, on both backends, so registering another tool named
  `task` raises, whichever backend runs.
- **MCP servers' tools on Deep Agents** (`AgentConfig.mcp_servers`, the same
  `MCPServerConfig` as on ADK). Each agent's servers open when the workflow
  initializes, one session per agent and server, and a model switch reopens
  them. As on ADK, `tool_filter` selects by the server's own tool names and
  `tool_name_prefix` renames each tool to `<prefix>_<name>`. Every call is
  gated under the `mcp` capability with the tool's name as the target: a
  rule such as `{"capability": "mcp", "target": "notion_*"}` allows a
  server's tools, and without one the user is asked. A text result is the
  tool's text, images pass through, and an MCP error result is
  `{"success": false, "error": "<its text>"}`. A call whose server goes away
  fails (`ConnectionError`) once its session ends: mcp's stdio client can
  leave a request written to a server that has just died unanswered, and
  the turn would wait for it forever. A server that does not start
  within its `timeout` (5 seconds by default) leaves the agent without its
  tools, and a tool whose name the agent already has, or `task`, is
  skipped. Neither stops the app: the next turn opens with a recoverable
  `ERROR` (`error_code` `mcp_unavailable` or `mcp_tool_skipped`) naming the
  server. `workflow.mcp.to_langchain_connection(cfg)` gives the
  `langchain-mcp-adapters` connection for a config.
- **Raw LLM logging on Deep Agents** (`raw_llm_logging`). Every model call
  of a turn is an `LLM_REQUEST` and an `LLM_RESPONSE`, in the stream and in
  `~/.<app>/logs/llm_events.jsonl` (owner-only, keys and tokens masked), as
  on ADK: each agent's and sub-agent's calls, the summary calls, and a call a
  tool makes (the `generate_simple` summaries of `web_fetch` and the
  knowledge base), which ADK's log does not see. Each record names its
  `agent` and its `purpose` (`agent`, `summarization` or `tool`). A request
  holds the model, the messages, the tool names, the system prompt and the
  other parameters sent (Claude's `cache_control` among them); a response
  holds the text and parts, finish reason, model version, usage, latency or
  error. The setting applies from the next turn. Usage is still reported by
  the stream's `LLM_USAGE` alone, and a log that cannot be written is
  skipped.
- **Agent Skills on Deep Agents** (`AgentConfig.skills`, resolved as on ADK:
  an absolute path to a skill folder, or a name under `skills_dirs`). An agent with
  skills gets the tools ADK offers, `list_skills`, `load_skill` and
  `load_skill_resource`, with ADK's arguments, results and error texts, and
  ADK's skills instruction at the end of its system prompt; as on ADK there
  is no `run_skill_script`. A resource is read from the skill as it was
  loaded. A PNG, JPEG, GIF or WebP image reaches a Claude, Gemini or OpenAI
  model with its result; any other binary resource, and any image on a
  configured provider (OpenRouter's included), is a status naming its type
  and size. The tools need no permission, as on ADK. An agent whose own
  tools already use one of these names fails to initialize with
  `AgentGraphError`, and an MCP tool of such a name is skipped with the
  `mcp_tool_skipped` notice. ADK's unload, search and lifecycle modes, and
  the `adk_additional_tools` and `adk_inject_state` frontmatter keys, stay
  ADK-only.
  `agentic_cli.tools.skills.make_skill_tools(skills)` returns the tools and
  the instruction.
- **Job resume on Deep Agents** (`job_auto_resume`, `/jobs resume`). A
  long-running tool's call gets the tool's pending result at once, and the
  turn ends. When the job finishes, `resume_with_job_result(record)` runs a
  turn in the job's conversation whose input is one user message the
  framework writes: `[Automatic job notification — not written by the
  user]`, then, as JSON, the summary-and-pointer payload ADK sends as the
  pending call's result. The root agent receives it, also for a job a
  sub-agent started. The message is marked in its `response_metadata`
  (`{"agentic_cli": {"kind": "job_result", "job_id": ...}}`), which no
  provider is sent; `recent_messages`, and so fact extraction, leaves it
  out, and the checkpoint keeps it for the model. `can_resume` needs the
  record's session and user, and that conversation in this app: with sqlite
  or Postgres a job that finishes after a restart still resumes, while with
  `memory` after a restart, or once the session was deleted, the CLI shows
  its "finished while its conversation was unavailable" notice and no turn
  runs. Each tool call runs as the active tool call
  (`agentic_cli.workflow.sessions.get_active_tool_call()`, a
  `ToolCallRef(call_id, name)`), and `JobManager.submit(resume_on_complete=True)`
  without a `call_id` takes the call's id from it (and its name, unless the
  tool gives one). So `examples/jobs_demo.py`'s `run_shell_job`, which reads
  its call id from ADK's `tool_context` (None on Deep Agents), runs
  unchanged. ADK and Deep Agents both build the payload with
  `agentic_cli.tools.jobs.resume.job_result_payload(record, result)`; what
  ADK sends is unchanged.
- **Two user settings choose how the CLI looks: `ui_theme` and
  `dialog_placement`.** `ui_theme` is `dark` (the default, agentic-cli's
  colors), `light`, `mono`, `terminal` (the terminal's own palette) or `auto`
  (thinking-prompt picks: `mono` under `NO_COLOR`, `light` or `dark` from
  `COLORFGBG`, else `terminal`), and the session is built in
  `get_theme(ui_theme)`. `dialog_placement` draws dialogs in a framed `box`
  (the default) or `inline`, as rows under the prompt. Both are the user's:
  `~/.<app>/settings.json` and the environment (`AGENTIC_UI_THEME`,
  `AGENTIC_DIALOG_PLACEMENT`, or the app's prefix) set them, a project file or
  a cwd `.env` that does is ignored with a warning, and a bad value fails when
  settings load. The new `settings_persistence.USER_PREFERENCE_KEYS` names
  them; they are the only user-scoped keys `/settings` may show, and it shows
  them only when an app lists them in `get_ui_setting_keys()`
  (`return [*super().get_ui_setting_keys(), "ui_theme", "dialog_placement"]`;
  `research_demo` does). A Save writes the value picked to the user file. Both
  switch while the app runs:
  - A new theme applies at once: `apply_settings` calls
    `session.set_theme(get_theme(ui_theme), repaint=True)` after its report
    lines, and not for a change it rolls back. The repaint clears the screen
    and the terminal's scrollback, shell output from before the session
    included, and prints the conversation again; messages and markdown take
    the new colors, while Rich panels and tables keep the colors they were
    printed in.
  - A new placement applies from the next dialog agentic-cli opens:
    `/settings`, the `/resume` picker, `/memory`'s dialogs and the tools'
    questions (permission prompts included) pass `placement=` from the
    settings each time, since thinking-prompt's session placement is fixed
    when it starts. An app's own dialogs keep that startup placement unless
    they pass `placement=` themselves.
- **ADK summarizes the main agent's conversation before it outgrows the
  model, as Deep Agents does.** ADK sent the whole session with every model
  call, so a conversation that outgrew the window failed every later turn
  (`context_window_*` only ever reached ADK's Live API). A manager built from
  agent configs now gives its App ADK's `EventsCompactionConfig` with the
  framework's summarizer (`workflow/adk/compaction.py`), at the main agent's
  trigger, the point both backends share (see Changed). Before each of the
  main agent's model calls ADK reads its last prompt's size; past the
  trigger, the earlier turns are summarized on the main agent's own model
  (thinking off, at most 8,000 tokens, with Deep Agents' summary prompt, now
  copied with LangChain's MIT notice into `workflow/summary_prompt.py`) and
  the summary is sent in their place from then on: user-role text starting
  "Here is a summary of the conversation to date:", as the first part of the
  first kept user message, so no provider sees two user messages in a row.
  The newest 12% of the trigger, and the current turn, are kept word for
  word; a cut never parts a tool call from its result; the session keeps
  every original event for `/sessions` and fact extraction. Nothing is
  summarized with no clean cut, or for a saving under a fifth of the trigger
  (the summary so far left out of it). The summary call is sized to the
  model that writes it: after a switch to a smaller model, the middle of a
  range too long for it is left out ("[... middle of the conversation
  omitted ...]", the summary so far kept whole), as LangChain does on an
  overflow but before the call, so a summary is still written. A summary
  call refused as too long all the same (a model whose window neither its
  listing nor its `models` entry gives counts as 128,000 tokens) is sent
  once more, sized to the limit the refusal states, else to half the
  window. While the summary is written the CLI shows "Summarizing the
  earlier conversation…", and the summary's usage and a `CONTEXT_TRIMMED`
  (`source="summarization"`) follow.
  Only the main agent's conversation is summarized: a sub-agent's run, on a
  child session of its own, is trimmed by the fit guard instead. ADK's own pass after each turn is
  switched off (`NoAfterTurnCompactionRunner`), so the prompt never waits
  for a summary after the answer. A summary that fails is one warning a
  turn, "Could not summarize the earlier conversation; the agent goes on
  without a new summary." (the text Deep Agents gives; the fit guard below
  says itself what it leaves out), and the next turn tries again (a later
  call of the same turn only once the range has grown); Ctrl+C during one
  writes nothing. A request still over its agent's input budget (the summary
  lags a call, a sub-agent may run on a smaller model, an unknown window
  counts as 128,000 tokens) has its oldest whole turns left out of that
  request only, by the fit guard (`workflow/adk/fit_guard_plugin.py`), which
  folds "[Earlier turns were left out to fit the context window.]" into the
  first kept message and reports `CONTEXT_TRIMMED` (`source="fit_guard"`,
  `turns_dropped`) once a turn. The raw LLM log (`raw_llm_logging`) records a
  request as it is sent, after that trim; the summary call and an overflow's
  retry are not in it. A native ADK YAML app gets it too (see Changed).
- **`EventType.CONTEXT_SUMMARIZING`**, from
  `WorkflowEvent.context_summarizing(agent=None)`: a summary of the earlier
  conversation is starting. It is reported as the summary call starts, while
  the turn's stream still waits on it (a summary can take a while at a
  large size), and the CLI shows "Summarizing the earlier conversation…" as
  the events box's status line until the summary's own usage arrives,
  printing nothing. What the summary did
  follows as `CONTEXT_TRIMMED`, whose factory takes keyword-only
  `messages_summarized`, `tokens_before`, `tokens_after` and
  `turns_dropped` (in `metadata` only when given); a Deep Agents summary
  reports the conversation's tokens before and after. On Deep Agents, what
  the run callback reports from inside a node now reaches the stream as it
  happens rather than with the node's output: `workflow/live_events.py`
  merges events reported during a turn into its stream (`LiveEvents`,
  `merged`, and the context-local `reporting`/`report`).
- **A tool result too big for the context is cut, and its full output
  saved**, on ADK and Deep Agents (`workflow/tool_output.py`). No tool result
  was capped before: `read_file` returned a whole file, `execute_python` its
  whole output, and MCP tools and a sub-agent's answer anything, so one large
  result could fill the context. Now any result longer than
  `tool_result_max_chars` (50,000 characters, at least 2,000;
  project-settable, and a `/settings` change rebuilds the agents) reaches the
  model with its shape and as much of its beginning and end as the limit
  holds: in a dict the longest strings are cut, so `success`, `error` and
  the other keys stay, each cut string keeping its head and tail around
  "…[N characters cut]…". A note under `truncated` (replacing a tool's own
  flag), or appended to a string, says how much was cut and where the full
  output is: `./.<app_name>/tool-output/<tool>-<12 hex>.txt`, which the
  agent pages through with `read_file` (offset and limit), with no
  permission prompt inside the project. That file is private (0600, in a
  0700 folder git ignores) and written to be read in pages: a cut string is
  written whole on its own lines after the result's other values, since a
  JSON string is a single line, and lines over 2,000 characters are split,
  so a one-line output (minified JSON, base64) pages too. As for
  `web_fetch`'s saved pages, the location is fixed, a symlinked folder is
  refused, and cleanup after each save (outputs older than 7 days, then the
  oldest past 100 MB, sparing those saved in the last minute) deletes only
  the folder's own files. A save that fails never fails the call: the
  result is still cut, its note says the full output could not be saved,
  and the log warns once per folder. Reading a saved output back cuts it
  again without a second file. Every result is covered: registered, MCP and
  skill tools, `job_result`, and a sub-agent run's envelope (`task`'s
  result, on both backends, and the one the notice after a sub-agent's
  view carries, saved under the instance's name). A string that holds a
  JSON object (the envelope, a framework tool's dict in a Deep Agents
  `ToolMessage`) is cut as that dict and given back as JSON, so its parent
  reads JSON still. ADK's
  `ToolResultCapPlugin` caps every agent but one with `after_tool_callback`s
  of its own (a native ADK YAML app's), which ADK would skip once it cut;
  Deep Agents' `ToolResultCapMiddleware` sits between the permission gate
  and the tool-error middleware, so an error result is capped too. Each
  tool's own limits stay; this is the net beneath them. ADK's Claude and
  OpenAI Responses adapters send a model only a result's `content`, or else
  its `result`, so on ADK the note is put there as well.
- **`AgentConfig.inherit_context`: a sub-agent sees its task alone, or its
  parent's conversation too**, set per agent on ADK and Deep Agents
  (`inherit_context:` in the framework's agent YAML too). False, the default,
  sees only the task its parent gives it; True also sees the parent's
  conversation as it stands, after any summary and without the parent's
  reasoning, the same way on both backends: the run starts from that
  conversation (on Deep Agents less the message that called `task`, which
  ADK's copy keeps), then its task message, which ends with a note
  (`agents/brief.py::INHERITED_CONTEXT_NOTE`) that the conversation is its
  parent's and its task the message the note ends:
  without it, Claude at times answered the user's request to the
  coordinator instead of its own. On ADK the conversation's events are
  copied into the instance's child session, once, at its first run (a
  follow-up does not see the parent's newer turns); on Deep Agents they are
  the run's first input messages, which its own summarization compacts when they are too
  large for its model, and `ForeignReasoningMiddleware` leaves out the
  reasoning of AI messages another agent wrote, so the run is never sent its
  coordinator's.
  `validate_agent_graph` raises `AgentGraphError` for `inherit_context=True`
  on the root, on an agent with sub-agents of its own or on an
  agent below another sub-agent (it is for the main agent's own
  sub-agents), and for a value that is not True or False.
- **`BaseWorkflowManager.context_budget(agent_name=None)` and
  `root_agent_name`**: an agent's context numbers as its backend summarizes
  and trims by them, the root agent's by default. A frozen `ContextBudget`
  (`workflow/context.py`): the model's `window` (128,000 with `window_known`
  False when the model's is unknown), the input `budget`, the summary
  `trigger` and the `keep` tail, computed when the models are resolved,
  before any service is built. It raises `RuntimeError` before the manager
  initializes and `KeyError` for an agent whose context the manager does not
  manage, a native ADK YAML app's whose model does not resolve; LangGraph
  manages none, and its `root_agent_name` is None. On ADK and
  Deep Agents every `LLM_USAGE` an agent's call reports now carries `agent`,
  that agent's `context_trigger` and `window_known`; a summary's carries
  those of the agent it summarized. A sub-agent's call stays
  `purpose="subagent"`, an inheriting one's too: its prompt holds the
  conversation, but it is not the main agent's context.
- **The status bar shows how close the main agent is to its next summary**:
  `ctx 45k/170k (26%)`, its last prompt against the prompt size at which
  its conversation is summarized (the `context_trigger` its usage carries)
  rather than the raw window, since on a 1M-token model "/1M" would hide
  that the summary comes at 200,000. The bar names the main agent's own
  model (it named the default model, beside the main agent's trigger). A
  sub-agent's call and a summary's never move it, an inheriting sub-agent's
  neither. On a model whose window is unknown, on LangGraph and for a native
  ADK YAML app's main agent whose model does not resolve, it is the prompt
  alone, `ctx 45k`. A `/settings` change
  that rebuilds the agents shows the new trigger at once, not after the
  next call. Token counts read "146k", not "146.0k".
  `/status` adds the main agent's rows after Services: Main Agent (its name
  and model), Context Window (or "unknown, 128k floor in use"), Input
  Budget, Summarize At and Last Prompt; a manager that manages no context
  shows only the last prompt. A summary or a trimmed request is one warning
  that says what happened: "Context summarized: 48 messages, 152k → 9k
  tokens" (`source` `summarization` or `compact`), or "Context: 3 earlier
  turns left out of this request to fit the window" (`fit_guard`); another
  source's trim reads as before. A sub-agent's own is named first,
  "researcher: context summarized: …". `UsageTracker` keeps `context_trigger` and
  `window_known` beside `last_prompt_tokens`, and `format_context()` gives
  the segment.
- **`BaseWorkflowManager.compact(session, focus=None)` summarizes a
  conversation now**, whatever its size: what `/compact` runs. It is the
  base's: it runs a backend's `_compact_turn(session, focus)` as a turn of
  the conversation (`_turn`), and `supports_compact` says whether a backend
  has it, derived from that hook (or a backend's own `compact`) as
  `supports_sessions` is (without either, `compact` raises
  `NotImplementedError` before any turn; LangGraph has none). ADK and Deep
  Agents summarize the main agent's conversation as
  they do when it grows, but whatever the last prompt's size and the
  saving: `focus` is spliced into the summary prompt ("Focus the summary
  on: …"), and the same tail is kept word for word (the newest 12% of the
  trigger, cut where a user's message starts, never between a tool call and
  its result, never inside the newest turn). On ADK it runs ADK's own
  compaction once, on a fresh read of the session, with the main agent's
  summarizer asked for now. On Deep Agents it uses the root agent's own
  summarization middleware, kept when the agents are built
  (`build_agent_tree(..., summarizers=...)`): the thread's messages, with
  the summary so far applied, are cut by that rule, a copy of the
  middleware's LangChain helper writes the summary, and it is stored as
  Deep Agents stores its own, a `_summarization_event` written as the model
  node (`aupdate_state(..., as_node="model")`) that replaces the summary so
  far; the next request sends one summary, and the checkpoint keeps every
  message. That summary is marked with the newest answer it was written
  after: until a newer one, the count that answer reported (the prompt the
  summary replaced) no longer makes the next call summarize again, which
  would have lost the focus, as ADK's engine ignores a count from before a
  summary. It returns a frozen `CompactResult(messages_summarized,
  tokens_before, tokens_after)` (`workflow/context.py`), or None when there
  is nothing to summarize (no conversation yet, or nothing before the kept
  tail), and reports what a summary in a turn reports
  (`CONTEXT_SUMMARIZING`, the summary's usage, then `CONTEXT_TRIMMED` with
  `source="compact"`, once the summary is stored) to the caller's live
  events (`live_events.reporting`). It runs under turn admission, so it
  never interleaves with a turn or a job's resume; a cancel writes nothing
  and never says a summary was made; a summary that fails raises the
  provider's error, and one that comes back empty `ValueError` ("… wrote
  an empty summary"), with no warning of its own. A native ADK YAML app
  whose main agent's model does not resolve has none: `supports_compact` is
  False once it is built, and `compact` raises `NotImplementedError`. Both
  rest on private ADK and Deep Agents methods,
  each pinned by a contract test (`deepagents` stays on 0.7.x).
- **`/compact [focus]` and `/new`**, the two commands the overflow message
  names, and their public twins `BaseCLIApp.compact(focus=None) ->
  CompactResult | None` and `BaseCLIApp.start_new_session() -> str`, which
  an app can call too. `/compact` summarizes the main agent's conversation
  now (the manager's `compact()`), on what the rest of the line asks for if
  anything (`/compact keep the API decisions and open questions`). It runs
  as a turn runs (`MessageProcessor.process_compact`, under the app's turn
  lock): the events box says "Summarizing the earlier conversation…" while
  the summary is written, its tokens count in the totals, Ctrl+C stops it
  ("Operation cancelled...", once) with nothing written, and "Context
  summarized: N messages, X → Y tokens" says what it did. A second one
  replaces the first summary, on both backends. `ctx` stays the main
  agent's last prompt until its next call, which shows the smaller
  context. It says "Nothing to summarize yet." with nothing before the kept
  tail (or no conversation yet), "Could not summarize: <error>" once when
  the summary fails (the error's type when it has no words), and "/compact
  is not supported on this backend" on LangGraph, with no events box (and
  for an app whose main agent has no context budget). `/new` starts a new
  conversation without a
  restart, under the turn lock: memories are proposed from the conversation
  being left first when `auto_extract_session_facts` is on, as at exit,
  under the status line "Looking for memories to propose…" (a failure
  never stops it); a new 12-hex session id is adopted once the workflow has
  taken it; the task box and the usage counters start over
  (`MessageProcessor.reset()`), and the status bar is drawn again. It says
  "New conversation <new>. Previous: <old>, listed in /sessions.", or
  "New conversation <new>." when the conversation left is in no store (no
  turn ran in it, or the workflow failed to start, which no longer stops
  `/new`). On `session_store=memory`, which writes no conversation to disk,
  the app keeps one conversation at a time: the one left is dropped from the
  store once the switch is made, after its memories are proposed (its
  `delete_session`, shielded: a Ctrl+C stops the wait, not the drop; on
  another backend the manager released takes it along; one it cannot
  confirm gone, the workflow being down or its lookup or delete raising, is
  dropped once a workflow is ready: before the next turn, or right after
  the turn whose own start revives the workflow, and always before that
  turn's delivery of finished jobs, `/compact` and the next `/new`), the
  line says
  "Previous: <old>, not kept (session_store is memory).", and a finished job
  of it is told as unavailable, as a deleted conversation's is. Ctrl+C
  stops it like any request, "Operation cancelled...", once, with nothing
  changed. The model and the settings, "Allow for this
  session" grants, sandbox kernels and background jobs stay. A job started
  in the old conversation still reports to it: once it has finished it
  waits until that conversation is opened (`/resume` tells it when
  `job_auto_resume` is on; the status bar's `↻N` counts it), and is never
  told in the new one, whose `ctx` and task list it would move. `/new
  <backend>` starts the new conversation on another backend (see Changed),
  which starts a new manager on the run's services: the "Allow for this
  session" grants, in-process jobs, sandbox kernels, knowledge bases and
  embedding model are handed over (**A manager's services can move…**); and
  a finished job of the conversation left waits for it on its own backend
  (the other backends' stores are asked before a conversation is called
  gone), told once `/resume` opens it there. `/clear` is still a screen clear.
- **A session list's rows: `SessionInfo` and `session_info()`.**
  `list_sessions(*, user_id=None, limit=None)` returns one frozen
  `SessionInfo(session_id, title, turns, updated, backend=None)` per stored
  conversation, newest first (`limit` keeps the newest), on every backend, and
  `session_info(session_id, *, user_id=None)` one conversation's, or None
  when it is not stored (`SessionInfo` is exported from `agentic_cli`). The title is the
  first prompt on one line (`agentic_cli.workflow.sessions.session_title`:
  control and invisible format characters removed, the zero-width joiners
  kept, whitespace collapsed, at most 80 characters,
  a longer one cut with "…"); the turns count what the user typed, not a
  job's notice or resume, a delegated request or a summary; `updated` is
  when it last changed. ADK keeps the title and the turns in two
  session-state keys, `agentic_cli.title` and `agentic_cli.turns`, saved
  with each user turn's message (`Runner.run_async(state_delta=)`), so
  listing reads no events; a conversation stored before them is read from
  its events, for the rows returned (one that cannot be read is listed by
  its id alone), and nothing is written back (its place in the list stays). Deep Agents reads both from each conversation's newest
  checkpoint; LangGraph knows only the id. `backend` names the backend that
  keeps the conversation in a `SessionReader`'s rows and the CLI's listings
  (None in a manager's own). `/sessions` lists every installed backend's
  conversations (`BaseCLIApp.list_conversations()`) and shows the backend,
  the title (as
  typed, neither Rich markup nor emoji codes, as the id is; "(no prompt
  yet)" for a stored one without, nothing where the backend cannot tell, as
  on LangGraph) and the turns; `--delete=<id>` deletes on the backend that
  keeps it (`BaseCLIApp.delete_conversation(session_id, backend=None)`,
  held there with `conversation_held(session_id, backend=None)`), refuses an
  id two backends keep, naming both, unless `--backend=<name>` picks one, and
  refuses to delete the conversation the user is in
  (`BaseCLIApp.session_backend` names its backend, and
  `BaseCLIApp.session_store` the run's store; on `session_store=memory`
  `/sessions` lists and deletes none: see Changed, **`/sessions` and
  `/status` on the memory store…**).
- **`/resume [<id>]` reopens a saved conversation without a restart**, and
  its public twins `BaseCLIApp.resume_session(session_id) -> bool` and
  `BaseCLIApp.pick_session() -> str | None`. `/resume` opens a picker, "Resume
  a conversation": the 50 newest other conversations of every installed
  backend, newest first, each
  with how long ago, its turns, its backend (once a row is on another
  backend than the running one), its title and its id (in that order, so a
  narrow terminal clips the title, not what tells rows apart); Enter opens one, Esc
  keeps the current one ("No other conversations to resume." when there are
  none); the id it returns is a `PickedConversation`
  (`agentic_cli.cli.session_resume`), a `str` naming its backend. `/resume
  <id>` opens that one. A conversation belongs to one backend for its whole
  life, and one another backend keeps opens there: it is held there (one
  another process has open is refused before anything starts), the
  memories of the one left are proposed while its backend runs, that
  backend starts on the run's services (`WorkflowController.switch_backend`),
  and the line says "Resumed on deepagents: …"; a backend that fails to
  start changes nothing ("Could not open '<id>': deepagents did not start:
  …"), and a Ctrl+C once it runs opens the conversation, then goes on. Each
  other backend's store is read through its `SessionReader`, opened for the
  look and closed after it (`agentic_cli.cli.stored_conversations`): a
  backend whose store fails is left out (logged, and named when an id is
  not found), and so is one whose extra is not installed. An id two
  backends keep (an earlier build switched the backend under an open
  conversation) opens on the running backend, and "'<id>' is also a
  conversation on deepagents: /resume lists it." says so; the picker opens
  the row picked. Under the turn lock it reads the
  conversation first, so one that is not stored ("No conversation '<id>'
  found.", also when another process deletes it while it opens), already
  open ("Already in this conversation.") or unreadable
  ("Could not open '<id>': <error>") changes nothing; then, as `/new` does,
  memories are proposed from the conversation left (when that is on), the
  id is adopted once the workflow has taken it, and the task box and the
  usage counters start over. It says "Resumed: <title> (<id>, 12 turns, last
  active 2h ago)." and shows the last 10 messages again, the user's as typed
  and the main agent's as a turn shows them, each cut at 2,000 characters,
  after "… N earlier messages" when there are more. Ctrl+C stops it like any
  request. Background jobs keep reporting to the conversation that started
  them. A conversation's memories (`auto_extract_session_facts`) are proposed
  once per conversation used: on leaving it (`/new`, `/resume`) or at exit,
  only when a turn ran in it since it was opened, so switching back and
  forth, or resuming one and leaving it as it was, files no duplicates. On
  `session_store=memory`, which keeps one conversation at a time, `/resume`
  is refused, picker and all, before anything is looked up
  (`resume_session()` returns False, `pick_session()` None, with no
  dialog), saying "session_store is memory: conversations are not kept. Set
  it to sqlite to keep and resume them (applies at the next start)."
- **`BaseCLIApp.main()`: every app takes `--continue` and `--resume
  [ID]`.** Point an app's console script at it (`my-app =
  "my_app.cli:MyApp.main"`): it parses the session flags
  (`agentic_cli.cli.session_args`: `add_session_arguments`, `SessionStart`,
  also exported from `agentic_cli.cli`, `parse_session_start`) and the app's
  own (`add_arguments(parser)`), builds the app with `from_args(args)` (by
  default `cls()`; it returns `Self`), sets its
  `session_start`, runs it and exits with its `exit_status`. `-c`/`--continue`
  resumes the newest saved conversation of every installed backend once the
  prompt is up, or says "No
  conversation to continue; starting a new one."; `-r`/`--resume <id>`
  resumes that one, on the backend that keeps it (the settings' when both
  do): the backend is found from each installed backend's store before the
  workflow is built, so the run builds that one, once; it refuses one that
  is not saved before the prompt is
  drawn ("No conversation '<id>' found: <app> --continue opens the newest,
  /resume in the app picks one.", status 1); a resume that fails once the prompt is
  up says so ("Could not open '<id>': …", or, when it opened, "Opened '<id>',
  but could not show where it left off: …"); Ctrl+C while it runs ends the
  app, as at an idle prompt (a Ctrl+C before the prompt, while the workflow
  starts, ends it with status 130). `--resume` needs its id: the picker is
  `/resume`, in the app, and `--resume` alone is refused with "--resume needs
  a conversation id: --continue opens the newest, /resume in the app picks
  one" (status 2; `session_args.SessionArgumentParser`, the parser `main()`
  builds). A
  workflow that cannot start keeps the prompt and says how to resume after
  `/settings` (the conversation `--continue` chose named); a backend without sessions refuses both (status 1); a store that fails refuses
  `--resume <id>` (status 1) and starts the others in a new conversation,
  saying why. On `session_store=memory`, which keeps no conversation,
  `--resume <id>` is refused with the line `/resume` says (status 1) and
  `--continue` starts a new conversation, saying why once, neither waiting
  for the workflow. At exit, a saved conversation a turn ran in is named:
  "Resume this conversation with: <app> --resume <id>" (`python3 -m <pkg>`
  with the interpreter as it was run, `python3 <script>` for a script or a
  zipapp, path quoted, or the console script: its name when PATH finds it,
  else its path; a Windows launcher counts as the console script), or "… with
  /resume <id>" for an app not run through `main()`. `BaseCLIApp` now
  defines `main`, `add_arguments`, `from_args`, `session_start` (a
  `SessionStart`; `ValueError` for an app built with `session_id=`) and
  `exit_status`: an app's own attributes of those names move.

### Changed

- **A sub-agent's plan and task list are its own, on both backends.** An
  instance's first run starts with no plan and no tasks (its follow-ups
  continue its own), keeps what it saves (its last plan and tasks are on
  its record and its `AGENT_RUN` end, a cancelled run's too, and `/agents
  <id>` shows them after its result),
  and writes nothing of them to its caller: the conversation's plan and task
  list, and the status bar's task box, are the coordinator's alone, and two
  runs at once no longer overwrite each other's. Only the outside-content
  mark reaches the conversation.
- **A conversation's sub-agent transcripts are deleted with it, on both
  backends, and no first run reuses one.** Each sub-agent instance's
  transcript is, on ADK, a child session of its conversation (app
  `<app_name>--agents`, id `<conversation id>/<instance>`, the conversation
  id's `%` and `/` percent-encoded, so an app's id holding a `/` shares no
  id with another conversation's) and, on Deep
  Agents, a checkpointer thread of its own (`[app, user, session,
  "<instance>"]`; every sub-agent is compiled on the manager's checkpointer,
  where it had none), which its follow-ups continue and no conversation
  list, `/resume` picker or `--continue` shows. Deleting the conversation
  deletes them first, events and all, then its sub-agent records, then the
  conversation, so a delete cut short leaves the conversation, by which the
  rest is found again, whoever deletes it: `delete_session`, a
  `SessionReader` (`/sessions --delete` on another backend's conversation),
  `/new` on the memory store, and a conversation already gone leaves none
  behind (`adk/sessions.py::delete_children`: the child sessions its records
  name, which name every transcript, since a first run's is made only once
  its start is stored; a listing's only for records that do not read; Deep
  Agents deletes the instances' threads the same way). The
  manager forgets the conversation it deletes (its sub-agent records, the
  record of a failed turn's calls and every stop, its usage ledger, its
  numbering), so a conversation of the same id starts from `researcher-1`.
  Instances are numbered from the conversation's stored records, and each
  turn's first run past the instances the conversation's store keeps
  besides (`BaseWorkflowManager._stored_instances`, asked once per
  conversation per turn, under a lock of the conversation's own: the
  instances its records name, none without records, and the store's own
  look, ADK's listing or Deep Agents' threads, only for records that do not
  read; `AgentRuns.number_from`), whoever ran them: a manager before a
  restart or a switch of backend or store, or another process that had the
  conversation between two turns.
  `researcher-2` follows a stored `researcher-1`, whose transcript stays as
  it was. A first run whose instance the store keeps all the same fails
  rather than replace it.
- **One `task` tool on both backends, which takes a brief.** **Breaking:**
  ADK offered one tool per sub-agent (`researcher(request=...)`) and Deep
  Agents its own `task(description=, subagent_type=)`; now every agent with
  sub-agents (or types it may start at run time: see Added: **Agent types
  started at run time…**) is offered the framework's `task`, the same on both
  (`workflow/agents/brief.py`): `agent_type`, one of the types the calling run
  may start (its own sub-agents first),
  each listed in the tool's description with what it does and the brief
  fields it requires, then the brief, `title` and `objective` (required),
  `deliverable`, `constraints`, `known` and `done_when`, then `tools` (and, for
  a type with model choices, `model`: see Added: **`task`'s `tools` and
  `model`…**). The run's first
  message is the task message, `# Task: <title>` and a section per filled
  field (`## Objective`, `## Deliverable`, `## Constraints`, `## What is
  already known`, `## Done when`). A call whose brief misses a field its
  type requires, or names a type its run may not start, starts no run:
  its result is `{"success": false, "error": ...}` naming what to fix. A
  instance's first run starts with no plan and no tasks (its follow-ups continue its own), and what it saves stays with it (the
  status bar's task list is the conversation's alone). On ADK nothing else
  of a run's session state reaches its caller but the outside-content mark:
  any other key an app's ADK tool writes in a sub-agent run stays in the
  instance's child session, and a `user:` or `app:` scoped one is kept under the
  child app (`<app_name>--agents`), so the conversation never sees it, where
  in 0.6 such keys reached the conversation; nor does a run read the
  conversation's other keys. On ADK each sub-agent type runs on a
  runner of its own over the manager's session service, on a child session
  of its instance (app `<app_name>--agents`, id `<conversation id>/<instance>`,
  the conversation id's `%` and `/` percent-encoded), which no conversation list shows, and, an agent of its own there, its system
  instruction gets ADK's identity line after its prompt as the root's does
  (`You are an agent. Your internal name is "<name>".`, then its
  description); on Deep Agents each type's graph runs apart from
  its caller's stream, in a task of its own (Deep Agents'
  `SubAgentMiddleware` and its fork are no longer used).
- **A delegation's result is the run's envelope, JSON, rather than bare
  text, on both backends.** The parent reads `{"success": <completed>,
  "agent": "<instance>", "run": "<run id>", "status": "<status>",
  "partial": <bool>, "result": "<its last text>", "error": <null or one
  line>}`: a failed run's `error` is the provider's reason (where ADK said
  "Dynamic node <agent> failed"), its `result` the text it wrote before it
  failed, a refused run's `a model refused the
  request` with the refusal notice as its `result`, an interrupted run's
  `interrupted before it finished`. The envelope of a run that ended
  partial (its step limit, a cut answer), failed or cancelled ends with
  `"open_tasks"`: the descriptions of its own tasks whose status is not
  `completed`, in its list's order, when it has any
  (`envelope(open_tasks=)`, `open_task_descriptions`), so its parent can
  continue it with `message_agent`. No delegation is an error result any
  more ("Error running sub-agent: …" is gone): the envelope says how the
  run ended. A run's result is its last text, a reply that also called a
  tool included, so an empty final answer after it leaves that text; a run
  that wrote none completes with an empty result, shown `No answer` (an
  inheriting run's result is only what it wrote, never a reply from the
  conversation it read). The envelope is written unescaped
  (`ensure_ascii=False`), and one over `tool_result_max_chars` is cut as a
  dict, its `result` shortened and the note under `truncated`, so it stays
  JSON. The delegation's `TOOL_RESULT` carries the envelope as
  `metadata["result"]`.

- **Every `LLM_USAGE` counts the same way on both backends.** `prompt_tokens`
  is every input token, cache reads and writes included, and
  `completion_tokens` every output token, thinking included
  (`workflow/usage.py`'s `normalized_tokens`). On ADK, a Gemini or Claude
  reply's `completion_tokens` now includes its thinking (ADK's adapters
  report it apart, `thoughts_token_count`), as Deep Agents' did, and a
  Claude or OpenRouter cache write is reported (`cache_creation_tokens`).
  The raw LLM log's usage records count the same way, and langchain-openai's
  priority and flex tiers' cache and reasoning parts count as the standard
  tier's.
- **A native ADK YAML app runs as an app built from configs; only the building
  of its agents differs.** In 0.6 a native app (`adk_config_path`) and one
  built from `AgentConfig`s ran the same plugins. What 0.7.0 adds to an app
  built from configs (the summary, the fit guard, the overflow handler, the
  tool result cap, interrupted calls, the memory index, the tool thread pool,
  the job notice) is a native app's too: the run reads what it needs from the
  tree, whoever built it (`workflow/adk/build.py`). Its YAML is loaded, and
  the code it names imported, when the manager validates its agents, before
  any model, service or store (the settings' API keys already exported, so
  a module that reads one as it is imported finds it), and once per
  manager: a retry after a failed start and a model switch build on the
  same agents, where 0.6 loaded the YAML again and ADK refused a
  module-level `code:` agent ("already has a parent agent"). An edit of the
  YAML takes effect in a new manager. What changes for an app moving from
  0.6:
  - The root must be an `LlmAgent`. A `SequentialAgent`, `LoopAgent`,
    `ParallelAgent`, a workflow or another class at the root raises
    `AgentGraphError` naming it: make an `LlmAgent` the root, with the other
    agent as its sub-agent.
  - A YAML ADK cannot load raises `AgentGraphError` (a `ValueError`), "cannot
    load the native ADK app <path>: <type>: <ADK's message>", ADK's error as
    its cause, where 0.6 raised ADK's own (`FileNotFoundError`, a YAML
    `ParserError`, pydantic's `ValidationError`, `ModuleNotFoundError`).
    Catch `AgentGraphError`, as for a config-built graph.
  - Agent names must be unique across the tree, as in a config-built graph
    (ADK requires it only among siblings): a name used twice raises
    `AgentGraphError` ("Duplicate agent name(s): …"). Rename one.
  - A task-mode agent (ADK 2's `mode="task"`, through a `code:` sub-agent)
    raises `AgentGraphError`: "agent 'x' is in task mode, which is not
    supported; use a chat-mode sub-agent". ADK runs its delegation outside
    the tool pipeline and keeps the call open across turns.
  - Agent configs passed with `adk_config_path` (as
    `create_workflow_manager_from_settings` passes an app's) are ignored, with
    a warning (`adk_native_configs_ignored`), where 0.6 built the services
    their tools declared. Name the tools in the YAML instead: the services
    its registered tools declare are built.
  - Each agent's model is the one ADK runs it on (its YAML's `model` or
    `model_code`, else its parent's, else ADK's default), resolved through
    the model catalog for its context budget, its usage and the context
    cache; 0.6 named the default model for every agent. An agent whose model
    does not resolve gets no budget, with a warning
    (`adk_agent_model_unresolved`), and a main agent without one is not
    summarized (`supports_compact` is False once the app is built).
  - The agents that reply are the root and every chat-mode agent it
    transfers to: their text is the reply and what fact extraction reads,
    and a conversation their model no longer takes ends the turn with the
    clear error. Only the root's conversation is summarized and carries the
    memory index; an agent it transferred to is trimmed by the fit guard.
  - An agent's own callbacks run after every plugin, as ADK runs them, and
    only when none answered the call: before-model callbacks see the request
    after the fit guard, and before-tool callbacks do not run for a call the
    permission gate denied. An agent with after-tool callbacks of its own is
    left out by the tool result cap, so they still see every result whole.
- **A failed ADK turn yields one `ERROR` event instead of raising.** On ADK
  `process()` and `resume_with_job_result()` raised what failed a turn (a
  provider's error, a rate limit), where Deep Agents yielded one `ERROR`. On
  both backends a turn that fails now yields one `ERROR` that is not
  recoverable, last, and returns: its `content` is the error's text, its
  `error_code` the exception's type (or `CONTEXT_OVERFLOW`), and its
  `metadata` says whether a provider rate-limited the turn (`rate_limited`)
  and names the exception's type, or the code where none ended the turn
  (`error_type`), ADK's overflow answer and "returned no answer" included;
  `WorkflowEvent.turn_failed` builds it. An `ERROR` the turn already yielded
  that is not recoverable (the overflow handler's) is its only one. A cancel
  still raises `asyncio.CancelledError`, and a turn that cannot start (the
  backend not initialized or admitted, or its conversation unreadable before
  the run) still raises. The CLI says a rate limit from the event with the
  line it said for the raise ("Rate limited: … Send the request again once the
  limit resets."), and any other failure as `<the error> [<its type>]`, where
  on ADK it said `Workflow error: <the error>`; a manager that raises (an
  app's own, LangGraph) is said as before. The backends log the failure at
  info, its traceback at debug, and the CLI its record of it
  (`workflow_error_event`, `turn_rate_limited`) at info, so at the default log
  level the error is all that is printed over the prompt.
- **On ADK, task progress is reported when the task list changes, and a
  finished list stays.** ADK's `TaskProgressPlugin` reported the list after
  every tool call while there was one, and cleared it once every task was
  done, so `get_tasks` then answered an empty list. The event processor now
  reports `TASK_PROGRESS` after a tool call that wrote a changed list (from
  the call's state delta; a turn reports the first list it sees), as Deep
  Agents does, and the list stays until the model writes another. The plugin
  is no longer in the app's chain.
- **`/sessions` and `/status` on the memory store say the conversations are
  not kept.** With `session_store=memory` `/sessions` listed the run's
  conversation as a "Saved Sessions" table, and `--delete=<id>` deleted it,
  the one the user was in included. The CLI now keeps one conversation at a
  time there (`/new` drops the one it leaves, and `/resume`, `--resume` and
  `--continue` are refused), so `/sessions` says "session_store is memory:
  conversations are not kept. Set it to sqlite to keep and resume them
  (applies at the next start)." and `--delete` is refused with it; `/status`
  names the conversation the app is in "(not kept: session_store is memory)"
  where it said "(persistent)". The managers still keep several
  conversations in one in-memory store for an app's own code, and
  `BaseCLIApp.list_conversations()` lists them.
- **A conversation keeps its backend: `orchestrator` is the backend of new
  conversations, and `/new [backend]` picks one.** A `/settings` change of
  `orchestrator` swapped the backend under the open conversation, which
  went on in the new backend's store, where none of its history is. Each
  conversation now runs on one backend for its whole life. Changed while
  the workflow runs, `orchestrator` starts a new conversation on the new
  backend at once, through the app's `start_new_session()`, when nothing
  of the open one is stored (`ConversationCore.fresh`: it began in this run
  as a new one, no turn of it ran on a ready workflow, and an id the app was
  given was found empty; read under the turn lock): "New conversation <id>
  on deepagents."; otherwise it is saved, and its line says "(applies to
  the next /new)": nothing is rebuilt
  (`settings_persistence.NEW_CONVERSATION_KEYS`, beside `REBUILD_KEYS`,
  which no longer has it). Changed while the workflow is down and its next
  start builds a manager afresh, the next start runs the open conversation
  on the new backend when nothing of it is stored, held there (decided
  again once the change has the turn lock: a workflow an app's task started
  meanwhile is left for a new conversation, as a running one); otherwise
  the change applies to the next /new too, and the next start revives or
  rebuilds the conversation's own backend. A backend that cannot run is
  refused, whatever the conversation. `/new [adk|deepagents|langgraph]` starts a
  new conversation on the backend named, without saving it anywhere
  (`BaseCLIApp.start_new_session(backend=None)`, an additive keyword; the
  conversation left has its memories proposed while its backend runs, and
  the line names the new backend, and the one that keeps the conversation
  left); an unknown name, or a backend whose extra is not installed, is
  refused with the reason, and nothing changes (so is a backend named to an
  app whose `start_new_session` override takes none). `/resume`,
  `--resume <id>` and `--continue` open a conversation on the backend that
  keeps it (see Added: **`/resume [<id>]`…**), so the exit hint names the
  backend only for a LangGraph conversation (no reader reads LangGraph's:
  "(set orchestrator to langgraph first: it runs there)"), and the run's
  store after a change of `session_store` in the run. A model switch never
  changes the backend: `WorkflowController` runs the conversation's
  (`backend`; `switch_backend(backend)` starts another, for a conversation
  started or opened there, on the run's services), not
  `settings.orchestrator`, and `reinitialize` is always
  in place. The factory builds the backend it is given
  (`create_workflow_manager_from_settings(orchestrator=)`), says which the
  settings name (`orchestrator_of`) and checks one can run
  (`check_backend`).

- **The services a manager builds are one table,
  `agentic_cli.workflow.services.SERVICES`.** Each service is one
  `ServiceSpec`: its key, how it is built and closed, the tools it gives, and
  whether a tool may declare it. `service_registry.KNOWN_SERVICE_KEYS` and
  `BaseWorkflowManager._SYNC_SERVICE_CLOSERS` are read from it, and the
  registry keys are defined there (`service_registry` still exports them). A
  backend that adds a service of its own still overrides
  `_build_services_into`, `_get_service_tool_map` and
  `_SYNC_SERVICE_CLOSERS`.

- **Importing the ADK backend changes no logger, and a manager no longer
  re-registers Claude with ADK.** Importing `agentic_cli.workflow.adk.manager`
  set the `google_genai.types` logger to ERROR for the whole process;
  `configure_logging()`, which `BaseCLIApp` calls, does it now, beside the
  other third-party loggers it quiets (an app that configures its own
  logging may now see google-genai's "non-text parts in the response"
  warning). Each `GoogleADKWorkflowManager` construction pointed ADK's
  process-wide model registry at `DirectAnthropicLlm` for `claude-*` names
  again and cleared its cache; now only loading a native ADK YAML app does
  it, once per process (agents built from configs never go through the
  registry: `anthropic_llm.ensure_direct_anthropic`;
  `register_direct_anthropic` still registers when called).

- **A call to a tool name the agent does not have reads the same on ADK and
  Deep Agents, and is no warning.** The model reads ADK's own first two
  lines, "<name> failed: ValueError: Tool '<name>' not found." and the
  agent's tools by name, without ADK's advice to a developer ("Possible
  causes: …"); the log says `tool_not_found` at info, where ADK's
  `ToolErrorPlugin` logged `tool_raised` as a warning, with a traceback,
  over the prompt. It is the model's mistake, which it reads and corrects.
  On ADK the permission gate lets ADK's stand-in for the name through
  (`tool_error_plugin.is_unknown_tool`: a bare `BaseTool`, which runs
  nothing) to `ToolErrorPlugin`.

- **Every turn starts in `BaseWorkflowManager._turn`, and a job's resume and
  `can_resume` are the base's, over two backend hooks.**
  `resume_with_job_result` was not declared on the base: a backend wrote it
  and `can_resume` in full, and the CLI tested `hasattr(workflow,
  "resume_with_job_result")`. A turn of any kind (`process`,
  `resume_with_job_result`, `compact`) now starts with `async with
  self._turn(session_id, user_id) as ref:`, which names the conversation in
  the log context, enters turn admission and the workflow context, and
  yields the conversation's `SessionRef`. `resume_with_job_result(record,
  result=None)` is the base's: the record must name its conversation (its
  session and user, and its call where a backend's job answers it); then,
  as a turn of that conversation, the conversation
  must be there (the hook `_conversation_exists(ref)`), the result, when not
  given, is read from the job manager on a worker thread, and the hook
  `_deliver_job_notice(notice, record, result, ref)` tells the root agent
  `job_notice(record, result)` and yields the turn's events. `can_resume`
  makes the same checks without the turn. `supports_job_resume` is derived
  from the hook, or from a backend's own `resume_with_job_result`, which it
  keeps, and the CLI asks it; without either, `resume_with_job_result`
  raises `NotImplementedError` and `can_resume` is False. ADK and Deep
  Agents implement only the hooks.

- **`cleanup()` and `reinitialize()` are `BaseWorkflowManager`'s; a backend
  implements the release's hooks.** Both were abstract, so every backend wrote
  its own, and the base's `_release_resources` closed only the services: a
  backend that relied on it was still initialized after a cleanup, did not
  initialize again, and admitted the next turn against what it had released.
  The base now implements both, on one release (`_release_resources`, which a
  failed initialization's rollback runs too): it marks the manager
  uninitialized and drops its context budgets, memory index snapshots and
  model catalog, takes what the backend holds through two hooks,
  `_detach_backend()` (what each initialization builds: agents, a runner, MCP
  sessions) and `_detach_store()` (the store the conversations live in),
  starts closing the services on a worker thread, then closes the rest in one
  task of its own, which waits for the services last, each close isolated,
  awaited under a shield: a Ctrl+C during a model switch stops only the wait,
  and nothing is left open. Each hook is synchronous, detaches its handles and
  returns `(name, close)` pairs; both default to nothing, and one that returns
  an awaitable (`async def` by mistake) fails the release with a `TypeError`
  once the rest is released. A model switch
  (`reinitialize(preserve_sessions=True)`) keeps the store and the services
  with one mechanism, `_keeping(preserve)` (`_carrying_services` is its other
  name), also through a switch that fails. A backend now implements
  `backend_type`, `_get_state_tools`, `_do_initialize`, `process` and the
  hooks for what it holds, as the class docstring's example does; one that
  overrides `cleanup` or `reinitialize` keeps its own (the LangGraph backend
  does). The base also computes each agent's context numbers, once the models
  are resolved and before any service is built; a backend that summarizes by
  them says so in `_manages_context()` and reads `_budgets` in
  `_do_initialize` (ADK, whoever built its agents, and Deep Agents, do;
  LangGraph has none).

- **`/models` notes a thinking model that does not send its reasoning as
  text.** A model's `reasoning_text` (a `models` entry's, the shipped table's,
  or the one an OpenRouter listing gives a model that reasons) said whether it
  sends its reasoning as text, and nothing read it. The Thinking column now
  adds `· no reasoning text` to a model that thinks and does not (`on/off · no
  reasoning text`); the shipped table says almost every thinking model does,
  so only the exception is noted. It still changes nothing else: the adapters
  keep reasoning text whenever a server sends it.

- **`/help` lists the commands by category, and `/help <command>` shows one.**
  `/help` ignored its argument and printed one table, so the usage line and
  examples every command declares were shown nowhere. The list is now grouped
  by category (General, Session, Settings, Search, Workflow, Debug), and
  `/help settings`, `/help /settings` or an alias (`/help set`) shows that
  command's description, aliases, usage and examples; an unknown name says so.

- **Memories are markdown files, in a user scope and a project scope.** The
  memory store kept one `memories.json` per app and OS user, searched it by
  embeddings, rewrote it on every search to count accesses, and showed nothing
  to the model unless it searched. Each memory is now a file with a one-line
  description, a type (`user`, `feedback`, `project`, `reference`), its source
  and its dates: user memories in `<workspace_dir>/memory/`, project memories
  in `<workspace_dir>/projects/<name>-<hash>/memory/` (keyed by the working
  directory; none at home, `/` or above home). A person can read and edit
  them; the store picks up an edit at its next call, and never rewrites, moves
  or deletes a file it cannot parse (it lists it as a problem). Search is by
  keyword (BM25, the knowledge base's word rules) and writes nothing; the
  memory store no longer uses an embedding model. A change keeps the previous
  version for 30 days. The tools are `save_memory(description, content, type,
  scope="project", user_requested=False)`, the new `read_memory(item_id)`,
  `search_memory(query, limit=10)`, `update_memory(item_id, description=,
  content=, type=)` and `delete_memory(item_id)`; a duplicate description, a
  text over 4,000 characters or one that looks like a credential is refused
  with a result saying why. With `auto_extract_session_facts` on, the end of a
  conversation now files proposals (at most five, never one already known,
  repeated or discarded before) instead of writing memories; `on_session_end`
  returns them (`list[Proposal]`, was `list[str]`). At first start, 0.6's
  `memories.json` is imported once into the user scope: what the model saved
  as memories, what the extractor wrote as proposals, archived items not at
  all; the old files move into `memory/pre-0.7.0/`, and what a 0.6 session
  still running writes later is imported at the next start, new ids only (a
  memory deleted since stays deleted); extracted items past the inbox's 100
  stay only in `memory/pre-0.7.0/memories.json` (the log's `memory_imported`
  counts them as `proposals_not_filed`). A memory folder that cannot open (a
  link, which is refused, or a folder that cannot be written) never stops the
  app: a project scope that fails is left out with a warning, and a user scope
  that fails leaves no memory store, so the memory tools answer that it is not
  available. `agentic_cli.memory`'s store API is provisional.

- **The knowledge base keeps each folder in one SQLite file, `kb.sqlite`.**
  It holds the documents, their chunks, each chunk's keyword terms and
  vector, and a keyword index, and every change is one transaction. Search
  ranks by meaning with numpy over the stored vectors and by keyword with
  SQLite's FTS5 (BM25), so the `kb` extra no longer installs faiss-cpu, bm25s
  or rank-bm25 (torch, sentence-transformers and trafilatura stay), and a
  test's or an app's own embedding service searches by meaning without it. A
  0.6 folder is imported when it first opens: its documents are chunked
  again, and their vectors are embedded at the first open that has the model
  (the log gives the count and the time); its old files move to
  `pre-0.7.0/`, which can be deleted once the knowledge base looks right,
  and `embeddings/` is deleted (a `metadata.json` that is not JSON, such as
  a git-LFS pointer not pulled yet, leaves that scope out until it is). 0.6
  cannot read the new format: going back means restoring `pre-0.7.0/` by
  hand, and what a 0.6 session still running writes afterwards is moved
  into `pre-0.7.0/after-import-<time>/`, not into the knowledge base. `list_documents` returns documents
  without their text or chunks, with `Document.chunk_count`; `use_mock`
  means keyword-only, nothing embedded; a change that waits more than 60 s
  for another session raises `KnowledgeBaseBusy`. WAL mode needs shared
  memory, so a knowledge base on a network filesystem is unsupported.
- **`webfetch_max_content_bytes` limits a page's converted text, not its raw
  bytes.** It is how much of a page's text the summarizer sees, in bytes of
  UTF-8 (default 100 KB), counted after the whole page is converted, for every
  type, PDFs included. It and `webfetch_max_pdf_bytes` now have bounds (1 byte
  to 10 MB of text, and to 100 MB), so a project's settings file can no longer
  set 50 GiB or a negative value. `web_fetch` no longer uses `HTMLToMarkdown`,
  and `ContentFetcher`'s `FetchResult.content` is no longer what the summary
  is written from.
- **`web_fetch` answers an error, not a summary, for a page with nothing to
  summarize, and `URLValidator.resolve_and_validate` is a coroutine.** A page
  whose type is not text (an image, an archive, `application/octet-stream`), a
  PDF cut at `webfetch_max_pdf_bytes` (a cut PDF cannot be read: the error
  names the limit and the setting) and a page that converts to no text (an
  empty page, one its scripts build, a scanned PDF) return `success: False`
  without a summarizer call; before, the summarizer was given `[Binary
  content: …]` or nothing, and its answer came back as the page's summary.
  `URLValidator.resolve_and_validate(host, port)`, which `PinnedTransport`
  calls to resolve and check a host, must now be awaited: it resolves in a
  worker thread.
- **`edit_file` changes one place or nothing: text found more than once needs
  `replace_all=True`.** Without `replace_all` it replaced the first match and
  reported success, so when the text was in two places (`return None` in two
  functions) the model got `replacements: 1` for a place it may not have
  meant, and nothing said so. More than one match is now an error naming the
  count (include the text around the one to change, or pass
  `replace_all=True`), in regex mode too, and the file is left as it was;
  overlapping occurrences count. An empty `old_text`, which put the new text
  between every two characters, is refused, and a regex replacement naming an
  unknown group is an error instead of an exception.

- **On ADK, synchronous tools run in worker threads, as on Deep Agents.**
  An app's synchronous function tools, the framework's and its own, a
  native ADK YAML app's too, now run in ADK's tool thread pool with a copy
  of the turn's context
  variables, and the calls of one model step overlap; before, they ran one
  after another on the event loop. Such a tool must now be safe to run
  beside another call and off the loop's thread, as Deep Agents already
  required; async tools, plugins and callbacks stay on the loop. Python
  cannot stop a thread, so a call Ctrl+C left behind runs to its end in its
  own: a sandbox cell keeps its session busy (the session's next call waits
  for it), and quitting waits for such a call (a sandbox cell is stopped at
  exit). The framework's tools allow for it: calls on one sandbox session
  wait for each other, and `edit_file` and `write_file` take a lock per
  file, so two edits of one file at once no longer lose one (which Deep
  Agents already risked).
- **On ADK, an agent's prompt is sent as written.** ADK fills `{name}` in a
  prompt from the session state and raises `KeyError` for a name the state
  lacks, so a prompt quoting code (`f'{value}'`) or JSON failed every turn
  before any request, and one naming `{plan}` or `{tasks}` had the session's
  plan or task list spliced in once the state tools wrote it. An app built
  from `AgentConfig`s now has every agent's prompt sent as written, as Deep
  Agents sends it. A native ADK YAML app keeps ADK's templating; one
  translated from ADK YAML (`adk_config_mode="translate"`) is built from
  `AgentConfig`s, so it does not, and a warning
  (`adk_translate_instruction_template_dropped`) names the templates.
- **`app_name` comes only from the application.** It chooses the settings
  files, yet the environment (`AGENTIC_APP_NAME`, or an app's prefix) and the
  user file could set it too, after the files had been chosen by the class's
  name: the settings were read from `~/.agentic_cli/`, `/settings` saved to
  `~/.myapp/`, and the permission engine read `./.myapp/settings.json`'s deny
  rules. Only the constructor or the settings class sets it now; an `app_name`
  in the environment, either settings file or an env file is ignored, and one
  that differs is reported (`settings_app_name_ignored`, naming the source; in
  the project file or a cwd `.env` it replaces
  `untrusted_project_setting_ignored`). The one exception is the app's own:
  enabling pydantic-settings' `cli_parse_args` adds a command-line source
  above all of these, which can set it.
  **Breaking:** an app run under another name through `AGENTIC_APP_NAME` (or
  `"app_name"` in a settings file) needs the name in its settings class or
  constructor.
- **`/resume` reopens conversations; finished jobs resume with `/jobs
  resume`** (breaking). The old `ResumeCommand` is gone, and `/jobs`
  gains `resume`: it runs the resumes of finished, resume-flagged jobs, as
  `/resume` did ("No finished background jobs to resume." when there are
  none).
- **The research demo runs through `BaseCLIApp.main()`**: `research-demo
  --continue` or `--resume <id>`; its own `--session <id>` is gone.
- **The research demo offers a short list of models**: Gemini 3.5
  Flash-Lite and Gemini 3.8 Flash, Claude Haiku 5.5, Sonnet 5.5 and Opus
  5.5. The pickers offer those whose provider has a key (and each role's
  model): put the keys in `~/.research_demo/.env`. The demo defines no
  other provider: OpenRouter, or an OpenAI-compatible service, is the
  user's to define in `~/.research_demo/settings.json`, with its models
  (the demo's settings module shows OpenRouter's entry). A configured
  provider's model has no tier, so with only such a provider's key also
  choose the default model: pick one in `/settings`, which works while the
  workflow is down, or set `default_model` in
  `~/.research_demo/settings.json`.
- **A context overflow on ADK is recovered once, or ends in one clear
  error.** A model call the provider refused as too long raised its raw
  error ("Workflow error: prompt is too long: …"), and the next turn failed
  the same way. Now (`workflow/adk/overflow_plugin.py`) every provider's way
  of saying it is recognized (Claude's 400 and 413, OpenAI's
  `context_length_exceeded`, OpenRouter's and vLLM's "maximum context
  length", Gemini's token count, and an OpenAI Responses answer whose
  `status` is `failed`): the main agent's conversation is summarized at
  once, and the call is retried once as every later call will be sent, the
  summary and the turns it kept; a sub-agent's call (or one the summary
  cannot help) is retried with its oldest turns left out, which is reported
  once a turn as the fit guard reports its own. The retry is built from the
  request as it was before the model's adapter rewrote it (Gemini's context
  cache), and sent uncached. If that fails too, the main agent's turn ends with one
  `ERROR`, `error_code` `CONTEXT_OVERFLOW`: "This conversation no longer fits
  <model>'s context window. Use /compact or /new.", as on Deep Agents, and
  no reply is stored; a sub-agent's run fails, with one warning, "<agent>:
  the request no longer fits <model>'s context window.", whose words its
  coordinator reads as the run's error. Any other model error, and one that fails
  the retry, is the turn's one `ERROR`, the provider's own. The
  tracebacks ADK logs for a failed summary, model call or retry are logged
  at debug by the CLI, since the user is told otherwise: on ADK's
  compaction (`adk_compaction_failed`), node (`adk_node_failed`), runner
  (`adk_root_node_failed`, "Root node … failed.") and plugin-manager
  (`adk_overflow_plugin_failed`) loggers. Until now every failed model call
  printed one over the terminal.
- **ADK sub-agents are delegated to and return, as on Deep Agents.**
  **Breaking:** an agent built from a config is no ADK sub-agent of its
  parent: each is built on its own, and its parent calls it through the
  framework's `task` tool (see **One `task` tool on both backends…**) and
  reads its run's envelope as the call's result, in the same turn; the root
  answers the user, and the next turn starts at the root. No agent built
  from a config is offered `transfer_to_agent` any more, so a sub-agent no
  longer takes over the conversation on later turns. Sub-agents see only
  their task, where they saw the whole conversation (set
  `inherit_context=True` for that).
  `inherit_context` is for the main agent's own sub-agents:
  `validate_agent_graph` refuses it below another sub-agent, on every
  backend. A prompt
  that names `transfer_to_agent` should say to delegate to the agent
  instead, as the research demo's coordinator now does; an app that relied
  on a specialist keeping the conversation routes follow-ups through the
  main agent. The tool is the framework's (`adk/task_tool.py::TaskTool`),
  bound to the exempt `task` declaration where it is made; an application's
  `AgentTool`, a subclass or a look-alike of the same name is denied, and
  the sub-agent's own tool calls are gated as before. A delegating agent
  whose own tools include one named `task` fails to start with
  `AgentGraphError`, as on Deep Agents, and a sub-agent without a
  description is offered as "The <name> agent.", with a warning
  (`subagent_without_description`). A
  sub-agent's long-running tools are not wrapped as ADK's
  `LongRunningFunctionTool`: ADK pauses the whole invocation on a pending
  long-running call, inside a delegation too, which left the turn without a
  reply and the job's result inside the sub-agent. A sub-agent's job
  starter now returns the job's id like any tool, and when the job
  finishes the root agent is told in a message of its own, the one Deep
  Agents sends (`JOB_NOTICE_HEADER` and the payload, `job_notice` in
  `tools/jobs/resume.py`); the root's own job is told the same way. A
  native ADK YAML app (`adk_config_path`) keeps its transfers (see
  Changed), and only such an app now gets ADK's "no context_cache_config"
  advice (logged at debug).
- **A sub-agent's text is its activity, not the reply.** On both backends
  a sub-agent's `TEXT` event carries `metadata["agent"]` and
  `metadata["subagent"]`, and the CLI shows it as the events box's status
  line, `<agent>: <its first line>`, instead of printing it as a response:
  only the main agent replies to the user. On ADK a sub-agent's model call
  reports `purpose="subagent"` usage, as on Deep Agents, so its brief-sized
  prompt is not taken as the conversation's context, and fact extraction
  (`recent_messages`) reads only the user's and the main agent's text, not
  a job notice. A
  sub-agent whose model call or run fails does not end the turn, on either
  backend: its run fails, its coordinator reads the provider's reason in
  the run's envelope, and the user gets a recoverable `ERROR`,
  `<instance> failed: <the provider's reason>` (`researcher-1 failed: …`),
  with its error code, while the coordinator answers. Only the main
  agent's own failure ends the turn; cancelling still stops it all. A
  sub-agent's request still too long for its model fails its run on both
  backends, with one warning, `<agent>: the request no longer fits
  <model>'s context window.`, `error_code` `CONTEXT_OVERFLOW`, the words
  its coordinator reads as the run's error.
- **Models are named by reference or role, and resolved once, at startup.**
  `default_model`, `AgentConfig.model`, `Manager(model=...)` and
  `reinitialize(model=...)` take a `provider:model` reference or a bare model
  id as before; an agent's `model` may also be a role (`fast`, `strong`, or
  one the app names) mapped in `model_roles`. An agent without a `model`
  runs on the `default` role: `default_model`, else the newest default-tier
  model among the `models` entries the list offers (of the provider the list
  names first among those with one), else the newest default-tier model of
  the first provider with a key, in the order Google, Anthropic, OpenAI
  (with a Google key, no list and no listing yet, `gemini-3.8-flash`, where
  0.6 ran on `gemini-2.5-flash`); `fast` and `strong` are computed the same
  way, from their tiers.
  `initialize_services()` resolves the default model and every agent before
  it builds anything, and raises one `SettingsValidationError` that lists
  every agent that cannot run (a provider neither built in nor defined in
  `model_providers`, a provider that cannot be called, a thinking mode the
  model does not take), each naming the agent, the model and the allowed
  values; a role nothing can fill is said once, whatever the number of
  agents on it. A model its provider does not serve is not among them: it is
  warned of (see **A model the settings name is used…**).
  `validate=False` skips only the static checks of `validate_settings`. A
  bare agent `model` that is not a model id (such as `"mystery-model"`) is
  now an app role: it runs on the default model, with a warning once per
  process, where 0.6 refused to start; map it in `model_roles` or name the
  model.
- **`manager.model` is a `provider:model` reference** (`google:gemini-2.5-flash`,
  not `gemini-2.5-flash`), and so is the model the status bar shows. Code
  that compared it to a bare id compares to the reference, or takes
  `manager.model.partition(":")[2]`. Before initialization it is computed
  from the settings without the network.
- **Without a listing, the newest models are assumed.** While a built-in
  provider has no listing (before its first, or while every one has failed:
  a failed refresh keeps the last listing), the shipped table's lists stand
  in: Gemini 3.1 Pro (a preview), 3.8 Flash and 3.5 Flash-Lite; Claude
  Sonnet, Opus and Haiku 5.5, and Sonnet and Opus 5; and GPT-6.1 Sol and
  Terra, GPT-6 Astra, Sol and Luna, and GPT-5.6 Sol, Terra and Luna. 0.6's
  lists named Claude Sonnet 4, which Anthropic retired on June 15, 2026, and
  Sonnet 4.5, which it retires on November 30. OpenAI's capability tiers
  have a role tier: Luna is `fast`, Terra `default`, Sol and Astra `strong`
  (a tier's `-pro` id, the same model in a costlier reasoning mode, has
  none, so a role never picks it). So with only an OpenAI key and no listing
  yet, `fast`, `default` and `strong` run on GPT-6 Luna, GPT-6.1 Terra and
  GPT-6.1 Sol; GPT-6.1 Sol cannot stop reasoning, so thinking `none` runs it
  at effort `low`. Once OpenAI is listed, those of these models it serves
  come first, then any other reasoning model it lists (not GPT-4.1 or
  GPT-4o, which have no thinking knob: a `models` entry or an agent's
  `model` runs them).
- **Startup no longer lists models every time.** 0.6 listed the Google and
  Anthropic models at every start. Listings are now cached for 24 hours in
  `~/.<app>/model_cache.json` (private, versioned, holding no key, one entry
  per provider with its address and kind), and only the providers in use are
  listed: those of the `models` entries that can run and of the models the
  settings and the agents name, and the built-in providers with a key when
  the list offers no entry or a computed role has no model of its tier in
  it.
  Startup uses the models the settings name at once, and waits on a listing
  only to fill a gap they leave: no `models` entry can run (the list's tier
  models come from the built-in providers' listings), a role is computed (it
  has no model of its own: the start lists the provider of the entry of its
  tier it would take, unless a cached listing serves that entry, and with no
  such entry the built-in providers), or nothing describes a model they name
  (no cached listing has it, no family rule of the shipped table matches it,
  and its `models` entry, if any, does not give its `context_window` and
  `thinking`). Those listings run at once, each for at most 10 seconds, and a
  second round lists the built-in providers the first one's results put in
  use; a provider the cache holds a listing or a failure for is not waited on
  for the built-ins. Every other provider
  in use is listed in the background: one the cache holds nothing for, an
  older entry, an entry that lacks a model the settings name, and a listing
  that failed at startup (once). Until one succeeds the provider's ids are
  not checked and its models' limits and thinking come from the shipped table
  (an OpenRouter or configured provider's models run without thinking and
  with the 128,000-token window floor), which the warning says; the session's
  agents are resolved once, at startup, and keep that, and the listing
  reaches `/models`, the pickers, side calls and the next start. As in 0.6,
  an id the settings do not name (one `/models` looks up) that a provider
  does not list is rejected only when that provider's own listing succeeded;
  a failed, untried or older listing accepts it, and a listing grows older in
  a long session too: 24 hours after it was fetched it no longer rejects an
  id, and `/models <text>` lists the provider again. After a key change to an
  account with other models, run `/models refresh` to list again at once.
  Every process of the app shares the file, two releases of it included
  (a dev checkout beside the installed app): a listing writes only its own
  provider's entry and keeps every other entry as the file holds it, one this
  release cannot read included, and a failed listing never replaces the
  provider's listing of its address and kind. A file of a newer version is
  not read or written: this process lists for itself, keeps its listings in
  memory and says once why every start lists. A listing also records which of
  the models the settings name it lacked, so a model a provider retired costs
  one listing, not one at every start, whichever project's settings name it.
- **`budget` thinking on a model without budget thinking fails at startup.**
  Gemini 3 and adaptive Claude (4.6 and later) take levels, not budgets; 0.6
  reinterpreted `budget` on them (as a raw budget, or as plain adaptive
  thinking). Use `low`, `medium` or `high`.
- **Each ADK model has its own client, with a timeout and retries for its
  provider.** Each model's key is passed to its client. Gemini's goes in
  `client_kwargs`, where 0.6 relied on the exported `GOOGLE_API_KEY`.
  Timeouts and retries:
  - Gemini keeps google-genai's retries in the agent's config (server
    errors, not 429). It gains a 600-second timeout: it had none, so a hung
    connection hung the turn.
  - Claude's client has the `anthropic_request_timeout` and
    `retry_max_attempts` retries, as before.
  - GPT's and the configured providers' clients have a 600-second timeout
    (5 seconds to connect) and `retry_max_attempts` retries.

  A configured provider without `api_key_env` is sent the placeholder key
  `EMPTY`, never `OPENAI_API_KEY`.
- **Thinking `none` turns thinking off wherever the model allows it**, on
  every backend. 0.6 sent Gemini no thinking config for `none`, so Gemini
  2.5 Flash and Pro, and Gemini 3, kept thinking at their own default. Now Gemini 2.5
  Flash gets a budget of 0. A model that cannot stop thinking gets its
  least: Gemini 2.5 Pro a budget of 128, Gemini 3 its lowest level, and
  Claude Opus 5.5, Sonnet 5.5, Fable 5 and Fable 5.1, which reject thinking
  `disabled`, adaptive thinking at effort `low`. Anthropic's model listing
  says which Claude models cannot turn thinking off; without a listing, the
  shipped table names these four. Other Claude models are sent thinking
  `disabled` explicitly.
- **`generate_simple`, which writes summaries, runs on any default model.**
  It builds the default model through the backend's adapter (the ADK model
  factory, or the LangChain adapter on Deep Agents and LangGraph), with
  thinking off where the model allows it and the caller's `max_tokens`, and
  returns the answer without its thinking. 0.6 called the Anthropic SDK for
  Claude and the Gemini API for anything else, so a GPT default model, or a
  configured provider's, could not summarize.
- **ADK's "Sampling parameters … are ignored" warning no longer prints over
  the UI.** Temperature, top-p and top-k are dropped, with a debug log,
  before ADK sees them, whenever the model rejects them in its
  configuration: Claude while it thinks, the Claude models that take none at
  all (Opus 4.7 and later, Sonnet 5 and later, and Fable), and GPT reasoning
  models.
- **The ADK backend caches prompts.** `prompt_caching_enabled` (on by
  default) was ignored on ADK. Now, while it is on and any agent runs on
  Claude or Gemini (an agent without a `model` runs on the default model),
  the ADK app gets ADK's context cache, with ADK's defaults: a 1800-second
  TTL, and a Gemini cache made again after 10 invocations. A native ADK YAML
  app (`adk_config_path`) caches when ADK runs one of its agents on either.
  The cache belongs to the app, so the setting turns it on or off for every
  agent at once. What it does, and what it costs:
  - **Claude**: from the first turn, every request marks three cache
    breakpoints, on the last tool, the system instruction and the
    conversation so far. Claude bills a cache write at 1.25 times the input
    price and a read at a tenth of it or less, so a conversation's first turn
    costs a little more and each later one much less. The cache lasts 5
    minutes, and each read starts the 5 minutes again; ADK asks for Claude's
    hour-long cache, whose writes cost twice the input price, only for a TTL
    of an hour or more.
  - **Gemini**: from an agent's second turn, ADK creates a cache on Google's
    side holding its system instruction, tools and conversation so far,
    once that prefix reaches 2048 tokens (4096 on Gemini 3), and later
    requests name the cache instead of sending the prefix again. Google bills
    the cache's storage until it expires (30 minutes after it is made) or
    ADK replaces it, and bills the tokens read from it at its lower cached
    rate. A session that ends soon after its cache is made pays for the
    storage until the cache expires. Creating a cache may take at most 60
    seconds: a create that fails or hangs costs that turn its caching, never
    the turn, since ADK then sends the request uncached.
  - **GPT and the configured providers' models**: ADK sends them nothing
    new.

  Set `prompt_caching_enabled` to `false` (in `~/.<app>/settings.json`) to
  turn it off. While the app caches, ADK no longer advises an app with
  sub-agents to set a `context_cache_config`; when it does not, the CLI still
  logs that advice at debug. The CLI also logs at debug the notice ADK gives
  on a caching Gemini agent's first turn
  (`[EXPERIMENTAL] GeminiContextCacheManager: …`), as it does ADK's other
  experimental notices, so it does not print over the UI.
- **The LangGraph backend builds each agent's model once, from its resolved
  model.** 0.6 built a new model on every model call, from the model's name.
  Each model is now built once, at initialization:
  - Each agent's `model_settings` apply on LangGraph: thinking, `max_tokens`,
    sampling and `extra`. 0.6 ignored them and warned. The warning now names
    only `mcp_servers` and `skills`. An `extra` key the model's class does
    not take is logged and dropped, and `extra` cannot set the model, the
    host, the key or the headers.
  - Every model gets its key, a timeout and `retry_max_attempts` retries
    explicitly. Claude gets `anthropic_request_timeout`, where 0.6's
    `ChatAnthropic` had no timeout. The other models get 600 seconds (5
    seconds to connect for GPT and the configured providers). 0.6 left keys
    and hosts to the environment.
  - GPT runs on the Responses API with its reasoning effort and a reasoning
    summary. 0.6 used Chat Completions and sent no reasoning setting.
  - Gemini keeps its own default temperature unless the agent sets one. 0.6
    sent `ChatGoogleGenerativeAI`'s 0.7.
  - Thinking text reaches the thinking box for every provider. 0.6 showed
    none (see Fixed).
- **On LangGraph, a model is never sent another provider's reasoning.** A
  `/settings` switch that keeps the session, or a tree of agents on several
  providers, puts one provider's AI messages before another's model. Each
  agent's request now leaves out the reasoning other providers wrote:
  Claude rejects a thinking block it did not sign, which after a switch from
  Gemini failed every later turn, and Gemini warned over the UI on every call
  about each foreign block it dropped. The checkpoint keeps the reasoning, and
  a model's own reasoning still goes back to it.
- **On LangGraph, `prompt_caching_enabled` marks Claude's system prompt only
  for Claude on Anthropic's API.** The model's record decides this, not its
  name. 0.6 marked any model whose id began with `claude-`, including one
  served under that name by the user's own server. LangGraph caches nothing
  for Gemini; only ADK creates Gemini caches.
- **The `langgraph` extra needs Deep Agents' LangChain releases**:
  `langchain>=1.4.6`, `langchain-core>=1.6.11`, `langchain-anthropic>=1.7.6`,
  `langchain-google-genai>=4.4.2` and `langchain-openai>=1.7`. It adds
  `langchain-openrouter>=0.2`. These releases move other packages with them:
  - `anthropic` moves to 1.x, which a fresh install of agentic-cli already
    gets. anthropic 1.x runs on `httpx2`, so code that hands the Anthropic
    SDK an `httpx` client or timeout passes `httpx2` objects instead.
  - `openai` moves to at least 2.45.
  - `langgraph` moves to 1.2.16.
  - `pydantic` stays below 2.13, because every `openrouter` release caps it
    there; an install without the extra is not capped.
- **agentic-cli depends on `openai`** (`openai>=2.20,<3`, the floor of
  google-adk's own extra), because ADK's GPT and OpenAI-compatible model
  classes import it.
- **agentic-cli declares `python-dotenv`** (`python-dotenv>=0.21`,
  pydantic-settings' own floor), which it now imports to read a configured
  provider's key from the app's user-level env files. pydantic-settings
  already installed it.
- **agentic-cli needs SQLAlchemy 2.1.10** (`sqlalchemy[asyncio]>=2.1.10,<3`).
  Earlier releases (2.0 before 2.0.59, and 2.1.0 to 2.1.9) leave an aiosqlite
  cursor open when a cancel lands during a read (SQLAlchemy issue 13831): the
  SQLite session database stays locked, and an exit that ends background
  sub-agents' runs stalls on it.
- **A Gemini cache costs a turn at most one bounded attempt.** Deleting an
  agent's old cache (ADK does so once it has expired or served 10 turns) may
  take at most 60 seconds, as creating one may; before, google-genai sent the
  delete with no timeout, so an unanswered one held the turn. After a create
  that fails or times out, the agent makes no further attempt until its next
  turn, where ADK would have tried again at every tool step. ADK's warnings
  for a cache it could not create or delete are logged at debug
  (`adk_cache_create_failed`, `adk_cache_cleanup_failed`) instead of printing
  over the UI.
- **`validate_settings(settings, agent_configs=None)` checks without the
  network.** It checks that every model reference parses, that every
  provider a reference names is built in or defined in `model_providers`,
  that every provider a model runs on (the default model, each agent's, each
  role an agent names) can be called (a built-in has its key; a configured
  provider's `api_key_env` is set, in the environment or the app's
  user-level env files, or it names none), that no `models` entry asks an
  `openrouter` provider for `chat_template` thinking, that a built-in role
  computed rather than mapped has a model to be computed from (a configured
  provider's model has no tier, so without a Google, Anthropic or OpenAI key
  the default role needs `default_model`; said once, not once per agent at
  startup), and that some provider can be called; each message names the
  variable to set and where it is read. Whether a provider serves a model is
  checked against its listing, which warns of one it does not (see below).
  It no longer rewrites `default_model` or
  an agent's `model`: the deprecated-model upgrade is gone (see Removed).
- **A model the settings name is used as they name it, and checked.** The
  settings decide what runs: a provider that does not serve a model they name
  (a `models` entry, `default_model`, a role's model, an agent's or the
  manager's) no longer stops the start. Once a listing shows it, at startup
  or in the background, the list leaves the model out (`/models` says why),
  and one warning names it, the setting that names it and what to do ("Model
  google:gemini-9-ultra (agent 'writer') is not served by google: its listing
  lacks it, so a turn on it will fail at the provider. Choose a model google
  serves for agent 'writer' (`/models google:` lists what it serves)."; for an
  entry a computed role took at the start, that the role runs on it and to
  set the role or restart; for any other entry, "… in models is not offered:
  not served by google. Remove it from models, or name a model google serves
  …"). A computed role never takes an entry no listing has served: the start
  lists its provider first. A model nothing describes either runs on the
  conservative record (no thinking, the 128,000-token window floor, or the
  one of the two its entry does not give), which the warning says. A listing
  under 24 hours old read from the cache can predate a model the provider
  now serves (one released since, or newly open to the account), so its
  absence counts only once a new listing confirms it (in the background,
  once); the cache records the absence, so a retired model costs one
  listing, not one at every start.
- **`settings.set_model()` checks only the reference** (a role, or a
  malformed one, raises `ValueError`); `/settings` reinitializes the workflow
  and rolls the change back if the model cannot run. `default_model` must be
  a reference or a model id wherever it is set: a role, or a malformed value,
  fails when settings load, naming `default_model`.
- **`/settings` has a model picker per role.** The model picker, now
  Default Model (`default_model`), has two companions: Fast Model and Strong
  Model, which write `model_roles["fast"]` and `model_roles["strong"]`. Each
  offers the list, as `provider:model` references: the `models` entries
  that can run, then each model the settings, the agents and the roles name
  that can run by the same rule (a model is never both offered and left out);
  when the list offers no entry, each built-in provider with a key's newest
  fast, default and strong model. A listing never adds to it, where 0.6's
  picker offered every model the providers listed. A role's picker shows
  the model it maps, or the one it resolves to (offered even when the list
  leaves it out: see Fixed), and its menu shows each reference whole (the
  dialog is 80 columns wide).
  Picking a role saves that role alone into the project settings file's
  `model_roles` (the roles from the user file, the environment or the app's
  defaults stay where they are) and reinitializes the workflow with its
  sessions kept, as a model change does;
  a role the workflow cannot run is rolled back. The Thinking Effort
  picker's description says what the effort means for the default model,
  such as `high → anthropic:claude-sonnet-5-5: adaptive, effort high`.
  `BaseCLIApp.get_ui_setting_keys()` now returns
  `["model", "model_role:fast", "model_role:strong", "thinking_effort"]`. An
  app that overrides it with a list of its own shows only the pickers it
  lists: extend the default instead
  (`return [*super().get_ui_setting_keys(), "verbose_thinking"]`), and add
  `"model_role:<role>"` for a picker of one of its own roles.
  `settings.update_setting("model_role:<role>", ref)`, and the new
  `settings.set_model_role(role, ref)`, map one role.
- **agentic-cli runs on ADK 2.** It requires `google-adk[mcp]>=2.12,<3`
  (0.6.x required `>=1.34,<2`) and `google-genai>=2.30,<3`, and declares
  `sqlalchemy[asyncio]>=2.1.10,<3` itself, so installs pull SQLAlchemy and MCP
  SDK 2.x. ADK's `db` extra is not used: besides SQLAlchemy it brings Spanner,
  gRPC and Alembic, which nothing here needs. Sessions saved by 0.6.x open
  unchanged. The runner is built from an ADK `App`, which validates its name,
  so an `app_name` ADK rejects (it must start with a letter and hold only
  letters, digits, `_` and `-`, and cannot be `user`) now fails with a
  `ValueError` when the ADK manager is built, not on the first turn. Renaming
  such an app moves nothing with it: its 0.6.x sessions stay in the session
  database under the old name and no longer list, and `~/.<name>/` (user
  settings, saved grants, jobs) and each project's `./.<name>/` (project
  settings, knowledge base, fetched pages) are found by name, so move those
  folders to the new name to keep them. The CLI logs ADK's
  `[EXPERIMENTAL] feature … is enabled` warnings, and ADK's advice that an app
  with sub-agents set a `context_cache_config` (which ADK now gives only to
  an app that does not cache; see the caching entry above), at debug instead
  of printing them over the UI. An app that calls ADK's own APIs follows
  ADK's 2.0 migration notes; one that uses only agentic-cli's API changes
  nothing, unless its `app_name` is one ADK rejects.
- **A resource capability that names no resource is an error.** Registering
  a tool whose `filesystem.*`, `http.*` or `shell.*` capability has neither
  `target_arg=` nor `target=` raises `ValueError` (it warned since 0.6.1).
  Name the resource: `Capability("http.read", target_arg="url")`, or a fixed
  `target=` for a tool that always acts on one.
- **`ThinkingSettings.mode` accepts any lowercase name** (it accepted only
  `none`, `low`, `medium`, `high` and `budget`), so a per-agent native level
  of the agent's model, such as `xhigh`, `max` or `minimal`, validates.
  `resolve_model` checks it against the model's levels. A name that is not
  lowercase letters, digits and `_` (`High!`) is still rejected.
- **Settings validation errors no longer repeat the rejected value.** The
  value can be a credential (a key written inline in a `model_providers`
  entry, or a password in its `base_url`). The error still names the setting
  and says what it expects.
- **The workflow factory imports a backend only when it is chosen, and only
  that import reports a missing extra.** Each orchestrator has one entry
  (its manager class and its extra) in `workflow/factory.py`. Without the
  `langgraph` extra, `orchestrator="langgraph"` raises `ImportError` with
  `Install with: pip install 'agentic-cli[langgraph]'` and the original
  error. An `ImportError` raised inside a manager's constructor now reaches
  the caller as itself; 0.6 reported it as the missing extra. A native ADK
  YAML config still runs on ADK, with the same warning, whichever
  orchestrator is set.
- **The checkpointer factory and the raw LLM log are shared modules.**
  `agentic_cli.workflow.checkpointers.open_checkpointer(kind, *,
  sqlite_path=None, postgres_uri=None)` opens the memory, sqlite or Postgres
  checkpointer for any LangChain-based backend, and returns it with the
  context manager that owns its connection. LangGraph's
  `create_checkpointer(type, settings)` calls it and keeps its own file:
  `sqlite_uri` as given, else `{workspace}/checkpoints.db`.
  `agentic_cli.workflow.llm_log` holds the `raw_llm_logging` writer
  (`LLMLogWriter`, writing `~/.{app_name}/logs/llm_events.jsonl`,
  owner-only) and `redact_secrets`; ADK's `LLMLoggingPlugin` writes through
  it. The old import paths keep working
  (`agentic_cli.workflow.langgraph.persistence.create_checkpointer`,
  `agentic_cli.workflow.adk.plugins.LLMLoggingPlugin`), and neither backend's
  sessions nor its log records change.
- **The session settings say where each backend keeps its sessions.**
  `session_store`, `sqlite_uri` and `postgres_uri` name ADK's and Deep
  Agents' locations and say that sessions do not move between backends.
  `store_type` is marked LangGraph-only, and `prompt_caching_enabled` says
  Claude is cached on every backend and Gemini's explicit caches only on
  ADK. Only the descriptions change.
- **agentic-cli runs on thinking-prompt 0.4.** It requires
  `thinking-prompt>=0.4,<0.5` (0.6.x required `>=0.3.0,<0.4`); 0.4 renamed or
  removed most of the UI API the CLI was built on. **Breaking:**
  - `AppInfo` is only the startup banner (`name`, `version`,
    `welcome_message`), and `BaseCLIApp` sets the session's behavior,
    `echo_thinking=False` included, as every app set it. 0.4's `AppInfo`
    refuses `echo_thinking=` with a `TypeError`: drop it.
  - `get_styles()` is replaced by `get_theme(name)`, and
    `get_default_styles()` is removed. `get_theme("dark")` is thinking-prompt's
    dark theme in agentic-cli's colors, and any other name is
    thinking-prompt's own theme. An app still defining `get_styles()` fails
    at construction with a `TypeError` that names `get_theme()`, rather than
    starting with its colors silently gone. An app migrates in two edits:

    ```python
    # 0.6
    AppInfo(name="App", version="1.0", welcome_message=banner, echo_thinking=False)

    def get_styles(self) -> ThinkingPromptStyles:
        return ThinkingPromptStyles(thinking_box="fg:#9b59b6", ...)

    # 0.7
    AppInfo(name="App", version="1.0", welcome_message=banner)

    def get_theme(self, name: str) -> str | ThinkingPromptStyles:
        if name == "dark":
            return dataclasses.replace(ThinkingPromptStyles.dark(), thinking_box="fg:#9b59b6", ...)
        return super().get_theme(name)
    ```

  - Ctrl+C stops the request the agent is processing:
    `MessageProcessor.process()` and `process_resume()` raise
    `asyncio.CancelledError` instead of returning `TurnStatus.CANCELLED` (the
    value stays in the enum). The boxes the request's processing opened end
    with it, and `process()` / `process_resume()` print thinking-prompt's
    line, `Operation cancelled...`, once, in place of agentic-cli's
    `Cancelled.` warning, wherever the request was stopped: also with a
    question on screen, while it waited for the workflow to start, or while a
    job's resume looked its conversation up. A stopped job-resume turn is
    recorded as not delivered, as before. Code that drives turns itself
    catches the cancel, and prints no line of its own:

    ```python
    # 0.6
    result = await processor.process(...)
    if result.status is TurnStatus.CANCELLED:
        ...
    # 0.7
    try:
        result = await processor.process(...)
    except asyncio.CancelledError:
        ...
        raise
    ```

  - `settings_introspection.field_to_ui_item` returns 0.4's `CheckboxField`,
    `SelectField`, `DropdownField` and `TextField` (0.3's `CheckboxItem`,
    `InlineSelectItem`, `DropdownItem` and `TextItem`, with the same
    attributes and type rules). They are frozen, so what a caller used to set
    on an item afterwards is an argument now: `description=` (the description
    shown instead of the field's own) and `max_width=` (how wide a dropdown's
    menu may grow to fit its options):

    ```python
    # 0.6
    item = field_to_ui_item(key, field, current)
    item.description = text
    # 0.7
    item = field_to_ui_item(key, field, current, description=text)
    ```

  `/settings` is a `Dialog` with Save and Cancel buttons; 0.3's Ctrl+S save
  went with 0.3's settings dialog. `apply_settings(changes)` still receives
  only the keys the user changed, and a cancel (Cancel or Escape) or a Save
  with nothing changed says "Settings unchanged.". The task box ends with
  each turn, out of the transcript, and the next turn shows it again; 0.6
  left it above the idle prompt.
- **When a conversation is summarized is one point, set by two
  backend-neutral settings** (`workflow/context.py`). For a model with
  window W and output limit `max_tokens` M, the input budget is
  B = 0.95 W - M, and a conversation is summarized once a prompt reaches the
  smaller of `context_summarize_at` (0.85, from 0.5 to 0.95) of B and
  `context_max_tokens` (200,000; 0 for no ceiling, otherwise at least
  16,000), keeping the newest 12% of that word for word. On ADK this is
  new (see Added). On Deep Agents a
  1M-token model now summarizes at 200,000 tokens instead of about 800,000,
  and a model whose window is unknown (an OpenAI-compatible host's model
  whose `models` entry gives none, an OpenRouter id before a listing) counts
  as 128,000 tokens instead of getting Deep Agents' fixed 170,000 tokens or 6
  messages, which never fired on a 32k model. A model whose budget is under
  16,000 tokens fails to start with a `ContextBudgetError`, an
  `AgentGraphError` naming the agent, its model and its `max_tokens`, before
  any service is built or session store opened (the base computes the
  budgets once the models are resolved, so no embedding model loads first).
  That is a `max_tokens` close to the window, or **a window of 16,842
  tokens or less, whatever its `max_tokens` (breaking): an 8k or 16k local
  model that ran on 0.6 no longer starts**; 16,843 tokens is the smallest
  window that works. A summary the model writes no text for (Claude can
  refuse one) is not stored: the request goes on in full, the user is told
  "Could not summarize the earlier conversation; the agent goes on without
  a new summary." once a turn, as on ADK, and the next turn tries again (a
  later call of the same turn only once the range has grown). Both settings are
  project-settable, and a `/settings` change of either rebuilds the agents,
  keeping the conversation.
- **google-adk 2.13 is supported, as is 2.12.** The OpenAI-compatible model
  follows 2.13's copy of ADK's streaming loop (it builds a tool call's part
  in one expression; the part is the same), and `/compact` and the overflow
  summary leave 2.13's new `isolation_scope` argument of ADK's compaction at
  its default, a chat session's root agent's own.
- **google-adk 2.14 is supported, as are 2.12 and 2.13.** The runner that
  skips ADK's compaction pass after each turn takes the pass's argument under
  either name (`session` before 2.14, `invocation_context` from it). From
  2.14 ADK runs the model-error callback for a cancelled model call, so the
  fit guard releases its copy of that request at once instead of at the next
  turn, and ADK's OpenAI Responses adapter sends a tool result's whole dict,
  so a cut result's note can reach the model twice.
- **`list_sessions` returns `SessionInfo` rows, not dicts** (breaking for
  library callers): `session["session_id"]` is `session.session_id`,
  `last_update` (epoch seconds) is `updated` (an aware `datetime`), and
  `message_count` (every message, and always 0 on ADK) is `turns`. A
  backend of an application's own that keeps sessions implements
  `session_info` too, which `/resume` and the startup flags call.
- **The local `sandbox_execute` backend restricts nothing, and neither
  backend scans the code.** The `local` kernel started with an import
  blocklist (since 0.4.4) that refused whole packages by their top-level
  name (`urllib`, `http`, `socket`, `subprocess`, `shlex`, `ctypes`, `pip`,
  `setuptools` and others), so `import urllib.parse`, `xml.sax.saxutils` and
  `multiprocessing.pool` failed, and with them `scipy.stats`, scikit-learn,
  pyarrow, pypdf and pandas: the libraries the tool is for. It never isolated
  anything: `os.system`, a `%%bash` cell and `del sys.meta_path[0]` ran, as
  CPython has no in-process sandbox. Both backends also refused a cell with a
  line starting with `!`, or the `%pip`, `%system` and `%sx` magics, which
  stopped none of that either and refused plain Python whose continuation
  line starts with `!=`, as black formats a long comparison. Both are gone,
  and code runs as written: `!pip install` and `%pip` run too, and on
  `local` they install into the Python environment the app itself runs from
  (jupyter_client starts the kernel with the app's interpreter), so they can
  change or break the app's own dependencies. `local` runs the kernel on the
  host as the user, with the user's files, network and privileges; `docker`
  is the isolated backend (each session in its own container, with no
  network, a read-only root filesystem and no capabilities). The
  `sandbox_execute` docstrings, which are what ADK and Deep Agents send the
  model (they called it "a stateful sandbox"), the setting's description and
  the README now say so.

### Deprecated

- **`agentic_cli.workflow.adk.task_progress_plugin.TaskProgressPlugin`** is
  deprecated and will be removed in 0.8.0: the ADK manager no longer uses
  it, and its event processor reports task progress itself. Constructing it
  issues a `DeprecationWarning`; it still reports after every tool call and
  clears a finished list, but nothing drains its events.

- **Setting `BaseCLIApp.session_id`** is deprecated: switch with `await
  app.resume_session(id)` or `await app.start_new_session()`. It moved the
  next turn to another conversation and did nothing else. It still
  switches, as far as a setter can, with a `DeprecationWarning`: the
  conversation is held (one another process has open raises `RuntimeError`,
  and nothing changes), the one before let go, and the task list and the
  usage counters start over; the workflow is not told until the next turn
  names the id, and the memories of the conversation left are not
  proposed. None names no conversation, as before: the turns run in the one
  the workflow loaded last, which is held (the ready workflow's
  `session_id`).

- **`_release_resources(keep_session_service=True)`**, which kept ADK's
  session service through a release, is deprecated and will be removed in
  0.8.0. It still keeps the session store for that release, with a
  `DeprecationWarning`; release inside `with manager._keeping(True):`
  instead, as `reinitialize(preserve_sessions=True)` does. An override of
  `_release_resources` is called without the keyword during a model switch
  (the base keeps the store through `_keeping`): it reads
  `self._keeping_store` to know whether the store is being kept.

- **The LangGraph backend** (`orchestrator="langgraph"`,
  `LangGraphWorkflowManager` and its alias `LangGraphManager`, and the
  `langgraph` extra) is deprecated and will be removed in 0.8.0, with
  `workflow/langgraph/`. Move to the Deep Agents backend (see Added): install
  `agentic-cli[deepagents]` and set `orchestrator` to `deepagents`. An app
  that builds its manager itself builds
  `DeepAgentsWorkflowManager(agent_configs=..., settings=...)`, which takes no
  `checkpointer=`: it opens its own from `session_store`. Sessions saved by
  LangGraph do not carry over; they stay in `{workspace}/checkpoints.db`,
  untouched. The CLI says this in one warning at startup when the
  orchestrator is `langgraph`, and again on a `/settings` switch to it, and
  the `orchestrator` setting's description marks it. Building
  `LangGraphWorkflowManager` issues a `DeprecationWarning`. Python's default
  filters show it only when code run as `__main__` builds the manager, so a
  manager built by `create_workflow_manager_from_settings`, as the CLI builds
  it, prints nothing. A test suite that turns warnings into errors can ignore
  this one with the filter
  `ignore:LangGraphWorkflowManager is deprecated:DeprecationWarning`. The
  backend's known defects stay unfixed. `tools/langgraph/state_tools.py`
  stays, since Deep Agents runs on the LangGraph library.

### Removed

The APIs that 0.6.1, 0.6.3 and 0.6.4 deprecated for 0.7.0 are gone, with no
further deprecation step. So are the 0.6 model registry and the backends'
model code, which the model layer replaces (see Added) without a deprecation
step; each entry says what to use instead.

- **`SettingsPersistence.save()` without `keys=`, its `path=` dump,
  `SettingsPersistence.load()`, the default `app_name`, and
  `BaseCLIApp.save_settings()` without `keys`.** Settings are read by
  constructing the settings class and written by `save(settings, keys=...)`,
  which `/settings` calls through `save_settings(keys=...)`: `keys` is now
  required (and `SettingsPersistence(app_name)` needs its app name: the
  default, `"agentic"`, was no app's). The keyless save wrote every
  allowlisted field's live value, so a value from the environment or the
  app's defaults was frozen into `./.{app_name}/settings.json`, and a
  user-scoped field set to `None` never left the user file; the `path=` dump
  wrote the whole object to any file; `load()` returned the project file if
  there was one, else the user file, raw (no environment, no merge, no
  allowlist), and nothing called it. Name the fields the app changed:
  `keys=` of every field would freeze the environment's values and the whole
  `model_roles` dict, the very thing the removal ends. `save_settings` runs the
  file writes on a worker thread, off the event loop, and `/settings` no longer
  falls back on `save_settings()` for an override that cannot take `keys`: it
  reports "Settings applied but not saved: …". `save(settings, keys=None)`,
  which an override with the old `keys=None` default passes on, is a
  `TypeError` that says the keys to write are required.

- **`WorkflowEvent.tool_result(duration_ms=)` and `ExecutionTimeoutError`.** No
  backend passed `duration_ms`, so the CLI's "(N ms)" after a tool result never
  showed: the parameter, the `duration_ms` metadata key it set and the suffix
  are gone (an app that sets `metadata["duration_ms"]` on its own events no
  longer gets the suffix), and `error` is keyword-only, so a call that passed
  `duration_ms` fourth, positionally, is a `TypeError` rather than an error
  message of `150.5`. `ExecutionTimeoutError`, exported from
  `agentic_cli.tools` and aliased as `TimeoutError` in
  `agentic_cli.tools.executor`, was never raised: `execute_python` reports a
  timeout in its result (`success` false, `error` "Execution timed out after N
  seconds"), so there is nothing to catch.

- **research_demo's own `/memory`.** The built-in replaces it.

- **The 0.6 memory store API.** `MemoryItem` (now `Memory`),
  `ForgettingPolicy` (never applied), `MemoryStore(base_dir,
  embedding_service=)` (now `MemoryStore(user_dir, project_dir=None, ...)`)
  and its `store`, `store_with_similarity_check`, `load_all`,
  `apply_forgetting` and archiving `delete(purge=)`; the memory tools' `tags`,
  `importance`, `include_archived` and `purge` parameters and
  `similar_existing` result; `make_memory_tools`' unused `embedding_service`;
  `memory_tools`' re-exports of `MemoryItem` and `ForgettingPolicy`;
  `memories_embeddings.json`, `embedding_model.json` and the
  `memory_substring_search_only` warning. `search(query, limit=10)` still
  lists the newest memories for an empty query, but it returns `Memory`
  objects, which have none of `tags`, `importance` or `access_count`: an app
  with its own `/memory` command that read them (research_demo's did) reads
  `description`, `type` and `scope`, or lists everything with
  `MemoryStore.memories()`.
- **The knowledge base's FAISS and BM25 classes.** `VectorStore`,
  `MockVectorStore`, `create_bm25_index` and `matches_document_filters` are
  no longer exported, `KnowledgeBaseManager` takes no `vector_store` and has
  no `embeddings_dir` or `metadata_path`, and `DocumentChunk.embedding` is
  gone: the vectors live in `kb.sqlite` (see Changed).
- **The token-drop warning.** A prompt smaller than the last was taken for
  a trimmed context: "Context window trimmed: 10k → 5k tokens
  (token_drop_heuristic)", and the status bar's `ctx:` segment was marked
  "(trimmed)", so a summary's or a fresh session's smaller prompt set it
  off. A summary and a request trimmed to fit now report themselves (see
  Added). `UsageTracker.record()` returns None and takes no
  `context_trimmed_already`, and the tracker's "Context Window" row, which
  was the last prompt, is `/status`'s "Last Prompt".
- **The `context_window_enabled`, `context_window_trigger_tokens` and
  `context_window_target_tokens` settings.** Use `context_summarize_at` and
  `context_max_tokens` (see Changed). The three meant something different on
  each backend: on ADK they built a `RunConfig` compression that only
  Gemini's Live API read, so a normal turn was never managed; on Deep Agents
  they picked the summarization thresholds; on LangGraph they turned on a
  trim of each request to the target, which goes with them. A settings file
  that still holds one loads as before, the key ignored. A project file
  saved by 0.6.0 or 0.6.1's `/settings` holds the two token counts; like any
  key that names no setting, they are dropped silently, not given the
  "untrusted" warning a real setting a project may not set still gets.
- **`agentic_cli.knowledge_base`** (all ten modules, with the
  `KnowledgeBaseManager(settings=...)` signature, `extract_text_from_pdf` and
  `embeddings.resolve_embedding_device`). Use `agentic_cli.memory.kb` and
  `agentic_cli.memory.resolve_embedding_device`. The old class read the
  embedding model from the settings and summarized with the turn in
  progress; `KnowledgeBaseManager(base_dir)` does neither, and a knowledge
  base opened with another model re-embeds all its text. Pass both:
  `KnowledgeBaseManager(base_dir, embedding=memory_services.embedding_config(settings), summarizer=...)`,
  or open the workflow's scopes with
  `memory_services.open_knowledge_base(settings, summarizer=...)`. For
  `extract_text_from_pdf`, use `agentic_cli.tools.pdf_utils.extract_pdf_text`
  or `convert_document` from `agentic_cli.memory.kb`.
- **`agentic_cli.tools.search_sources.PaperResult`** and **`WebResult`**, which
  only the old package used. Search sources return `SearchSourceResult`.
- **`agentic_cli.tools.kb_convert`**. Import `convert_document`,
  `ConvertedDocument` and `UnsupportedDocument` from `agentic_cli.memory.kb`.
- **`agentic_cli.tools.memory_tools.MemoryStore(settings)`**. Use
  `agentic_cli.memory.MemoryStore(settings.workspace_dir / "memory")`.
- **`settings.knowledge_base_documents_dir`** and
  **`settings.knowledge_base_embeddings_dir`**. The knowledge base lays out
  its own folder, `settings.knowledge_base_dir`.
- **The `kb_ingest_url` tool**, also from `KB_WRITER_TOOLS`, `make_kb_tools`
  and the `agentic_cli.tools` exports. Read the page with `web_fetch`, then
  pass its `saved_path` to `kb_ingest_file`.
  `tools.webfetch.RedirectInfo` loses `from_url`, which only that tool read.
- **`requires="kb_manager"`**. Declare `requires="knowledge_base"`; a tool
  declaring `kb_manager` or `user_kb_manager` now fails to register, and the
  error names `knowledge_base`.
- **The `kb_manager` and `user_kb_manager` service keys.** The workflow
  publishes `knowledge_base` alone, and the knowledge-base tools read only
  that key: a registry holding only the 0.6.3 keys gives them no knowledge
  base. Publish a `KnowledgeBase` under `knowledge_base`, and use
  `knowledge_base.manager(name)` for one scope.
  The constants `service_registry.KB_MANAGER`, `USER_KB_MANAGER` and
  `DEPRECATED_SERVICE_KEYS` go with them.
- **`workflow.kb_manager`, `workflow.user_kb_manager`** and
  **`workflow.memory_manager`**. Use `workflow.knowledge_base` and
  `workflow.memory_store`.
- **`make_kb_tools(kb_manager, user_kb_manager)`**, **`make_kb_tools(kb_manager=...)`**
  and **`make_ingest_arxiv_tool(source, kb_manager=...)`**. The factories are
  `make_kb_tools(knowledge_base)` and
  `make_ingest_arxiv_tool(arxiv_source, knowledge_base)`, and raise
  `TypeError` when given anything but a `KnowledgeBase`.
- **`memory_services.build_memory_store`** and
  **`memory_services.build_knowledge_bases`**. Use
  `memory_services.open_memory_store` and `memory_services.open_knowledge_base`.
- **`agentic_cli.tools.google_search_tool`**. Use `agentic_cli.tools.web_search`.
  For native Google Search, ADK's `GoogleSearchTool` works as an agent's only
  tool (`include_state_tools=False`), but it runs inside the model, so the
  permission engine never checks it.
- **Public members nothing in the framework used**, with no deprecation step:
  `JobManager.mark_resumed` (use `begin_resume()`, then `complete_resume()`),
  `memory_services.build_knowledge_base` (`open_knowledge_base`),
  `BaseWorkflowManager.update_settings` (`reinitialize()`),
  `ToolRegistry.get_functions` (name the tools in `AgentConfig.tools`, which
  the framework resolves through the registry; `list_tools()` lists
  definitions, not callables to hand an agent), `ModelRegistry.set_default`,
  `ModelRegistry.discovery_complete` (`manager.catalog.is_authoritative(provider)`),
  `ModelSettings.common_params`, `workflow.retry.parse_retry_delay`
  (`is_rate_limit_error` stays), `file_utils.file_lock` and `FileLockTimeout`,
  `sandbox.backends.detect.docker_available` (`detect_docker().available`),
  `MessageProcessor.clear_task_state`, and `LLMLoggingPlugin.get_events`
  (`drain_events()`, which empties the buffer the ADK manager streams from)
  and `get_log_file_path` (the log is `~/.{app_name}/logs/llm_events.jsonl`).
- **Settings helpers** `is_google_model`, `is_anthropic_model`,
  `default_model_google`, `default_model_anthropic` and
  `ensure_workspace_exists`. Use `parse_ref(model).provider == "google"`
  (`from agentic_cli.models import parse_ref`); for a provider's newest
  default-tier model, `max((r for r in manager.catalog.records("google") if
  r.tier == "default"), key=lambda r: version_key(r.model)).model` (with
  `version_key` from `agentic_cli.models`); and
  `settings.workspace_dir.mkdir(parents=True, exist_ok=True)`.
- **Settings `webfetch_model` (`AGENTIC_WEBFETCH_MODEL`) and
  `sandbox_packages`**, which nothing read (`web_fetch` summarizes with the
  workflow's default model, through `generate_simple`). A settings file or
  environment that still sets them keeps loading; the values are ignored.
- **`tools.webfetch.ValidationResult.resolved_ip`**, which nothing read.
- **`agentic_cli.workflow.models`**: `ModelRegistry`, `ModelFamily`,
  `ModelInfo` and `DiscoveryState`, and their exports from
  `agentic_cli.workflow`. The model catalog replaces the registry, through
  `BaseWorkflowManager.catalog` once the manager is initialized
  (`from agentic_cli.models import ThinkingMechanism, parse_ref`):
  `get_available_models()` is `catalog.offered()` (the `models` entries
  and the models the settings and the agents name; the pickers' list is
  `catalog.offered(extra=model_services.role_models(settings, catalog,
  providers))`) or `catalog.records("google")`;
  `get_family(model)` is `parse_ref(model).provider`;
  `get_default(family)` is `manager.model`;
  `resolve_model(model)` is `catalog.record(parse_ref(model))`, which raises
  `ModelResolutionError` when the provider's fresh listing lacks a model the
  settings do not name (one they name is accepted, and warned of);
  `is_authoritative_for(model)` is
  `catalog.is_authoritative(parse_ref(model).provider)`;
  `supports_thinking(model)` is
  `catalog.record(parse_ref(model)).thinking.mechanism is not ThinkingMechanism.NONE`;
  and `await registry.refresh(...)` is `await catalog.refresh()`.
- **`BaseWorkflowManager.model_registry`**. Use `manager.catalog`.
- **Settings helpers** `get_model()`, `get_available_models()`,
  `supports_thinking_effort()`, `check_model()`, `set_model_registry()`,
  `has_google_key`, `has_anthropic_key` and `has_any_api_key`, and the
  constant `workflow.settings.THINKING_EFFORT_LEVELS`. `get_model()` is
  `manager.model`; `has_google_key` is `bool(settings.google_api_key)`;
  `has_any_api_key` is `any(model_services.provider_keys(settings).values())`
  (`from agentic_cli.workflow import model_services`);
  `check_model(model)` is `validate_settings(settings)` before startup, and
  `manager.catalog.record(parse_ref(model))` after it;
  `THINKING_EFFORT_LEVELS` is
  `typing.get_args(BaseSettings.model_fields["thinking_effort"].annotation)`.
  The others are covered in the `ModelRegistry` entry above.
- **The deprecated-model upgrade.** 0.6 replaced a model its registry
  marked deprecated with the newest of its family and tier; no listing ever
  set the mark. A model a provider no longer lists is warned of, naming the
  setting, and a turn on it fails at the provider: name a current one.
- **`agentic_cli.workflow.adk.transfer_tool_description`**, the plugin that
  rewrote the description ADK 1.x gave its `transfer_to_agent` tool (it told
  the model to call `TransferToAgentTool`). ADK 2's description is correct,
  so the plugin had nothing left to do. Nothing replaces it.
- **`DirectAnthropicLlm`'s `effort`, `extra_params`, `request_timeout` and
  `max_retries`**, and the `_ExtraParamClient` that sent them. ADK 2.12's
  `AnthropicLlm` sends effort itself and takes a pre-built client.
  `DirectAnthropicLlm` stays only as what a bare `claude-*` string in a
  native ADK agent YAML resolves to: Claude on the direct API, not on
  Vertex AI. Passing it a removed field now raises `ValidationError`, where
  0.6 would have ignored an unknown field. For an agent agentic-cli builds,
  set its thinking, such as
  `AgentConfig(..., model_settings=ModelSettings(thinking=ThinkingSettings(mode="high")))`
  or a native level such as `"xhigh"`, and the `anthropic_request_timeout`
  and `retry_max_attempts` settings. For an ADK agent you build yourself,
  pass a client to ADK's own class:
  `LlmAgent(..., model=AnthropicLlm(model="claude-opus-4-7", client=AsyncAnthropic(timeout=900.0, max_retries=3)), generate_content_config=AnthropicGenerateContentConfig(effort="high"))`.
  The imports are `from google.adk.models.anthropic_llm import AnthropicGenerateContentConfig, AnthropicLlm`
  and `from anthropic import AsyncAnthropic`. `extra_params` has no
  replacement; `ModelSettings.extra` still passes fields of the agent's
  `generate_content_config`.
- **`workflow.factory._is_claude_model`**, and its re-export from
  `cli.workflow_controller`. For a model id or reference, use
  `parse_ref(model).provider == "anthropic"`
  (`from agentic_cli.models import parse_ref`).
- **The ADK manager's private model helpers**: `_get_planner`,
  `_gemini3_thinking_config`, `_gemini25_thinking_config`,
  `_anthropic_thinking_budget`, `_anthropic_effort`, `_anthropic_max_tokens`,
  `_build_model_arg`, `_get_generate_content_config`,
  `_generate_config_kwargs_from_settings`, `_resolve_thinking` and
  `_resolve_model_for_config`, and `workflow.adk.manager`'s
  `_is_anthropic_model`, `_anthropic_uses_adaptive` and `_claude_version`.
  The model factory replaces them. To build an agent's model, resolve it
  and pass the result to the factory:
  `build_adk_model(resolve_model(...), settings=settings, app_name=app_name)`.
  Whether a Claude model thinks adaptively is in its record:
  `manager.catalog.record(parse_ref(model)).thinking.mechanism is ThinkingMechanism.ANTHROPIC_ADAPTIVE`.
  The imports are `from agentic_cli.models import ThinkingMechanism, parse_ref, resolve_model`
  and `from agentic_cli.workflow.adk.model_factory import build_adk_model`.
- **`LangGraphBuilder.get_llm()` and `get_thinking_config()`**, with the
  builder's `_THINKING_BUDGETS`, `graph_builder._has_thinking_knob`, and the
  LangGraph manager's private `_resolve_model_for_config` and default `_llm`.
  The LangChain adapter replaces them. To build a model, resolve it and pass
  the result to the adapter:
  `build_chat_model(resolve_model(...), settings=settings, app_name=app_name)`,
  with `from agentic_cli.models import resolve_model` and
  `from agentic_cli.workflow.langchain_models import build_chat_model`.
  `get_thinking_config(model)` has no replacement. A resolved model carries
  its thinking value (`resolved.thinking`, a `NativeThinking`), and
  `build_chat_model` puts it on the chat model. `LangGraphBuilder.build()`
  loses its `default_model` argument. It now takes every agent's resolved
  model by name, `build(agent_configs, models, tool_overrides=None)`, and
  keeps the chat models it built in `builder.chat_models`.
- **The shell toolset, `agentic_cli.tools.shell`.** It arrived disabled in
  0.3.3 and stayed so in every release (`_SHELL_TOOL_ENABLED = False`, which
  no setting changed), yet `agentic_cli.tools` imported and registered its
  `shell_executor` for every app, with about 3,900 lines of command analysis
  that could only answer "disabled"; `examples/shell_demo.py` printed its
  refusals, and its tests were the suite's expected failures. Gone with it:
  `shell_executor` and `is_shell_enabled` from `agentic_cli.tools`, every
  other name the package exported (`analyze_command`,
  `execute_with_approval`, `ShellSecurityConfig`, `CommandClassifier`,
  `RiskAssessor`, `ExecutionSandbox`, `AuditLogger` and the rest, but the
  OS-sandbox names it re-exported, now in `agentic_cli.tools.os_sandbox`), the tool's
  summary, the demo, and the `shell_sandbox_type`, `shell_docker_image` and
  `shell_timeout` settings, which nothing read (`"docker"` isolated nothing).
  A settings file or environment variable that still sets one loads as
  before, the key ignored. A future shell tool is an application's tool that
  declares `shell.exec` on its command, so the permission engine judges it
  and its prompt is the approval, and that runs the command inside the OS
  sandbox; not a second classifier with an approval path of its own. The
  `shell.*` capabilities and `ShellMatcher` stay. The OS sandbox, which
  `execute_python` runs in, moved to `agentic_cli.tools.os_sandbox`.
  **Breaking:** an import of `agentic_cli.tools.shell` or of any name above
  fails, and `agentic_cli.tools.shell.os_sandbox` has no forwarder: import
  `agentic_cli.tools.os_sandbox`.

### Fixed

- **The embedding model's first download draws no progress bars over the
  prompt.** The knowledge base loads its model as it opens, and on a first
  run sentence-transformers downloads it (about 90 MB for the default
  `all-MiniLM-L6-v2`) through huggingface_hub, whose progress bars went
  straight to the terminal, over the CLI's prompt. The load now turns them
  off for its duration (turned back on after, unless the application had
  them off; `HF_HUB_DISABLE_PROGRESS_BARS=0` keeps them) and says it
  downloads in one warning, `embedding_model_downloading`: a model whose
  config and weights are in the cache sentence-transformers reads
  (`SENTENCE_TRANSFORMERS_HOME`, else Hugging Face's), or a local folder,
  loads without it. `EmbeddingService.embed_text` draws no "Batches" bar
  either, which sentence-transformers showed for every query with
  `log_level` at info or debug (`embed_batch` already drew none).
- **google-adk 2.15: a Claude refusal reads as before, Deep Agents'
  `load_skill` answers as ADK's, and Ctrl+C during a tool call warns of
  nothing.** From 2.15, ADK's Claude adapter gives a reply with nothing in
  it (a refusal, or one cut at its token limit) an error code and words of
  its own ("Claude stopped with SAFETY ('refusal') and no content."), which
  the turn's `ERROR` repeated after "<model> returned no answer"; they say
  no more than the code, so they are left out (`ADK_CLAUDE_NO_CONTENT`), as
  ADK's words for an empty STOP reply are. Its words for another stop are
  kept: an empty reply whose context window filled up
  (`model_context_window_exceeded`) says so. ADK's `load_skill` also lists
  the skill's resources (`resources`), which the Deep Agents skill tool now
  does with ADK's own function on an ADK that lists them, so both backends
  answer alike on every ADK. And ADK hands a cancelled tool call's
  `CancelledError` to every tool-error callback for cleanup, which
  `ToolErrorPlugin` took for a tool that raised: each Ctrl+C during a tool
  call printed a `tool_raised` warning and its traceback over the prompt. A
  cancel is now no failure (`tool_cancelled`, at debug).

- **After a failed turn, a call that returned keeps its result on ADK too.**
  ADK stores a step's parallel results together, after the last, so a turn
  that failed in between (its one `ERROR`: a sibling call's permission check
  that raised, a store that refused the write) left a call that had returned
  without a stored result, and the next turn answered it "Interrupted before
  it finished", though it had run; a delegation's run ended `completed`
  while its coordinator read the interruption. ADK now keeps the failed
  turn's record of the calls that returned (`OpenCalls.failed`), as Deep
  Agents does: the next turn answers each with its result and the state it
  changed (`left_open`), any other as interrupted, and forgets the record
  once those answers are stored, so it answers no later call of the same id.

- **A timed-out `execute_python` stops the code and what it started.** The
  timeout killed only the process the executor started (the shell, or
  bubblewrap's monitor), so the code ran on: on Linux the sandbox's init,
  in a session of its own, outlived bubblewrap, and on macOS a process the
  code forked outlived `sandbox-exec`. The command now runs in a session of
  its own, and a timeout, a KeyboardInterrupt while it waits (in a caller
  on the main thread), or, in the CLI, a hangup or SIGTERM kills its whole
  process group and, on Linux, each child of it that left the group
  (bubblewrap's sandbox init, whose death ends every process in the
  sandbox); a signal the app ignores (under `nohup`) still changes nothing.
  A normal exit waits for a running call, as before (to its timeout), and
  then nothing it started is left; a run that ends on its own takes with it
  what it left in its group. Outside a pid namespace (on macOS, and on Linux
  without the sandbox), code that calls `setsid()` can outlive them (on
  Linux the walk only catches a direct child of a live group member).

- **`execute_python` runs inside bubblewrap on Linux.** It never did: every
  call was refused with "it did not start (bubblewrap, exit status 1): bwrap:
  Can't create file at ~/.bash_profile: Read-only file system" (or another
  protected file the home lacks: most homes lack some of `~/.bashrc`,
  `~/.bash_profile`, `~/.zshrc`, `~/.profile`, …, and `/System`, a macOS
  path in the same list, is on no Linux host), or, with `os_sandbox_strict`
  off, run without the sandbox. The bubblewrap backend bound `/dev/null`
  over each protected path that did not exist, and bwrap must make that
  mount point itself, which it cannot do below the read-only root; seen
  first on GitHub's ubuntu-26.04 runner, the first image with `bwrap` on
  it, and the same with every bwrap version. A missing protected path the
  read-only root covers is now left to it (the code still cannot create
  it). One the code could create (a project's `.git` before `git init`, its
  `.{app_name}` before the app makes it) is held by a placeholder, an empty
  folder bound read-only, which the wrap makes and removes once the last run
  holding it is over (`OSSandboxResult.release`, which the executor calls):
  bwrap would have left an empty file there, and an empty `.git` file breaks
  git ("invalid gitfile format"). A run never removes a folder it did not
  make: a protected folder that is there and empty (an empty `.git`) is bound
  read-only, and left as it was after a run that ended on its own (after a
  timeout, or a run a signal ended, the run's hidden hold file stays in it).
  The code runs as the sandbox's pid 1
  (`--as-pid-1`), so a run that returned has left no process behind; one that
  timed out, or that a signal ended, is not released, and its placeholder
  stays, holding the run's hidden hold file and protected, for later runs to
  hold. A placeholder that
  cannot be made where the code could still create the path fails the wrap.

- **A model call a tool makes reports its usage.** `generate_simple`
  (web_fetch's and the knowledge base's summaries, the memory proposals)
  reported no `LLM_USAGE` on ADK or Deep Agents, so the status bar's totals
  left them out. Nor did an ADK summary that came back empty, though its call
  was paid for.
- **A task that outlives its turn asks no one.** The input callback is
  context-local, and a task a turn started (`asyncio.create_task` copies the
  context) still held it after the turn ended: asked then, it opened a dialog
  outside any turn. Each turn now has a span, opened and closed by
  `BaseWorkflowManager._workflow_context` (`workflow/sessions.py`:
  `open_turn_scope`, `close_turn_scope`, `turn_has_ended`), which a copied
  context carries; `request_user_input` from a context whose turn has ended
  raises `UserInputUnavailable`, as with no approver attached: a question
  goes unanswered (`ask_clarification` says so) and a permission prompt is
  denied ("no rule + no interactive approver to ask"). Outside any turn,
  nothing changes.
- **A sub-agent's job no longer answers its parent's call.** After Ctrl+C,
  a call left open is answered with the state of the job it submitted
  (`workflow/interrupts.py::job_for_call`), matched by conversation and call
  id; a provider that repeats call ids across agents made a sub-agent's job
  the answer to its coordinator's open call. The job's `started_by` must now
  be the instance of the run whose call is answered (None for the root's). A
  sub-agent's call ADK left open (a crash's, answered at the next turn) gets
  no job, since its run is no longer known, and never the root's job of
  the same id.
- **A delegation's result looks the same on both backends.** ADK showed a
  sub-agent's answer as "Result: 1 items" (its delegation tool hands back
  `{"result": text}`) and Deep Agents as up to 200 characters of the whole
  answer. Both now show its first line
  (`tool_summaries.delegation_summary`), and a run that failed or was
  refused as a failed result (`Failed: <reason>` for a failure; on ADK it
  was a success holding "Error running sub-agent: …"), as the run's
  envelope says (`metadata["result"]`, a dict).
- **The raw LLM log times each model call on its own, and names its run.**
  On ADK, a call's `latency_ms` was measured from a clock kept by
  invocation, which every call of a turn shares: with parallel delegations
  one call was timed from another's request and the other not at all. Each
  call now has its own clock. Every raw record names its agent
  (`metadata["agent"]`, new on ADK) and, for a sub-agent's call, its run: in
  the stream (`WorkflowEvent.run`) and in `llm_events.jsonl` (`run`: agent,
  instance, run, parent run, depth), on both backends.
- **A sub-agent's refused or cut answer is said so, on both backends.** A
  sub-agent whose model refused reached its parent with no warning: as an
  empty result on ADK, and on Deep Agents before 0.7.34 as the sub-agent's
  last non-empty text (empty when it had written none); and an answer cut at
  the output limit passed as complete. Now the parent reads Deep Agents
  0.7.34's notice ("The subagent stopped because a model refused the
  request. … rephrase it or continue without it.") whichever deepagents is
  installed, and the run ends `refused`; a cut answer keeps its text (and
  its reasoning), followed by `[cut off at the output limit]`, its run ends
  `completed` and `partial`, and one recoverable warning names it
  ("researcher-1's answer was cut off at the output limit"). Both backends
  judge by `workflow/agents/outcome.py`. On ADK, `SubAgentOutcomePlugin` (in
  each sub-agent's runner's chain) reads the answer's `finish_reason`
  (Claude's `refusal` and a Chat Completions `content_filter` arrive as
  `SAFETY`, Gemini's blocks as themselves), the `error_code` ADK gives an
  answer with no content (a Gemini prompt's block reason), the reason an
  `OTHER` stop names in its error message (the OpenAI Responses API's
  `content_filter`) and the text `OpenAI refusal: <text>` (the Responses
  API's refusal). On Deep Agents, `SubAgentOutcomeMiddleware` (on every
  sub-agent's model side) reads the answer's `stop_reason`, `finish_reason`,
  `incomplete_details.reason` or a Gemini prompt block's
  `prompt_feedback.block_reason`, and a refusal it holds (a refusal block,
  `additional_kwargs["refusal"]`). `OpenAICompatibleLlm` (OpenRouter and
  OpenAI-compatible servers on ADK) dropped a Chat Completions `refusal`; it
  now gives it as the Responses adapter does, `OpenAI refusal: <text>`, so
  a root on such a server replies with that text where it failed with no
  answer. The root's own answers are otherwise left as their model gave
  them.
- **After Ctrl+C, a sub-agent's call never answers its parent's call of the
  same id, on both backends.** A provider that numbers its tool call ids per
  agent (`call_0`, ...) gives a sub-agent's first call the id of the
  delegation that started it, and its next ones the ids of its parent's
  other calls. On Deep Agents the delegation was then answered with the
  sub-agent's tool result. On ADK it was left unanswered (ADK's seals, and
  the framework's answer to calls left open, paired a result with a call by
  id alone) and dropped from the next request, and a call that had finished
  beside it lost its result. The record of a turn's calls (`OpenCalls`) now
  keeps each call under the run that made it (`run=`, by default
  `get_active_run()`). On ADK a sub-agent's calls are on its run's own
  child session, which its runner seals as it stops; a stopped turn
  answers, as it ends, the calls ADK's seals missed, from that record, and
  the framework's answer to calls left open pairs a result with a call on
  its own branch. The stopped delegation is answered "Interrupted by the
  user before it finished", at any depth, and a call that finished beside
  it keeps its result.
- **A `/settings` model picker offers the model it shows.** A picker showed
  its role's model even when that model was not among its choices (in 0.6, a
  `default_model` the model list did not include; now one the list leaves
  out, as its provider is not defined, has no key, or does not serve it), so
  a user who moved off it could not pick it back. The picker now offers it,
  first, as `<model> (current)`, and its description says it is not offered,
  and why ("Not offered (no key: set ANTHROPIC_API_KEY); agents without a
  model of their own run on it"). Left as it opened, or picked again, it
  changes nothing on Save.

- **On ADK and Deep Agents, a cleanup no longer freezes the app while the
  sandbox closes.** The sandbox's cleanup (`docker rm -f`, a kernel
  shutdown) ran on the event loop, so the app's exit, the old manager of an
  orchestrator change, a model switch that started afresh or a failed
  start's rollback stopped the app, Ctrl+C included, while it ran. The
  services close on a worker thread now, beside the rest of the release, and
  a cancel still stops only the wait; so do the services a cancelled start
  finishes building after the cancel. The deprecated LangGraph backend's own
  cleanup still closes them on the event loop.

- **`write_file` and `edit_file` of an existing file work on Windows with
  Python 3.12.** Keeping the file's permission bits called `os.fchmod`,
  which Python on Windows has only from 3.13, so every such call failed
  with `AttributeError`. Where the platform has no `fchmod` (there the
  bits mean nothing but read-only) the bits are no longer copied.

- **The ADK conversation store is owner-only.** `sessions.db` (the default
  `session_store`, sqlite) was created with the process's umask: 0644 in a
  0755 folder under the usual 022, so another account on the machine could
  read every conversation, though the raw LLM log of the same words is
  0600. The file is now created 0600 before the database opens it, in a
  folder created 0700 (a folder that exists is left as it is), and at the
  default location a file from an earlier version is tightened to 0600 when
  it is opened, with the `-journal`, `-wal` or `-shm` file a crash left
  beside it (`workflow.checkpointers.private_sqlite_file`, over
  `file_utils.make_private_file`; a symlink is left alone). A file that
  `sqlite_uri` names and that exists keeps its permissions: it may be
  shared on purpose (0660 in a team folder). Deep Agents' `checkpoints.db`
  is made the same way.

- **On ADK, an MCP tool's error result is a failed tool call.** A result
  the server marks `isError` was a `TOOL_RESULT` with `success=True`, shown
  as "Result: 2 items". It is now `success=False` with the result's text in
  `metadata["error"]` (its text blocks, a line each, or Deep Agents' words
  for one without text), shown "Failed: <text>", as Deep Agents reports
  it; the model reads the result as before. A framework tool's failed
  result names its error in `metadata["error"]` too, as on Deep Agents.

- **A finished job's result is no longer given up when its delivery stops
  before reaching the agent.** The CLI claimed a job's delivery before it
  checked that the workflow was ready and looked the job's conversation
  up: when the workflow had not started, or Ctrl+C or an error landed
  during the lookup, the delivery was recorded failed, which is final, so
  no later `/jobs resume` told the result, though nothing had reached the
  agent. The delivery is now claimed after those checks
  (`MessageProcessor.process_resume(claim=)`, called once the result can
  reach the agent), and a job whose delivery stopped before is told by a
  later one; an error there is said ("Background job 'build' could not be
  resumed now: …"), each time `/jobs resume` asks and once per job and
  conversation at turn ends. A claim taken by a request Ctrl+C stopped while it
  waited for the claim is handed back (`JobManager.release_resume`). Ctrl+C
  during the resume turn still records the delivery failed: the job's
  notice may already be in the conversation.

- **The status bar's `↻N` no longer counts a job whose result is being
  delivered.** It counted every finished resume job not yet delivered, so
  the job a resume turn was telling stayed counted while that turn ran. It
  now counts the jobs `/jobs resume` would tell, whose delivery has not
  started (`JobRecord.awaiting_resume`, what `JobManager.awaiting_resume`
  returns).

- **The prompt no longer freezes while another CLI of the app holds the
  jobs directory.** The CLI called the job manager on the event loop's
  thread: the status bar's poll every 2 seconds, each `/jobs` subcommand,
  and the resume coordinator (listing, claiming and closing the deliveries
  of finished jobs, at a turn's end and by `/jobs resume`). Each call takes
  the jobs directory's lock, which every CLI of the app shares, so while
  another held it (its `/jobs clean` over large job folders, say) the
  prompt, its redraws and Ctrl+C waited too. Those calls now run on a
  worker thread; Ctrl+C stops waiting for one and says "Operation
  cancelled...", and a cancel or a clean under way finishes.

- **The documented lifecycle contract says what the code does.** The README's
  "Turn and lifecycle contracts", `CLAUDE.md` and `BaseWorkflowManager`'s
  docstring said `initialize_services()` takes the turn lock. It takes only the
  lifecycle lock (a turn initializes before it takes the turn lock);
  `reinitialize()` and `cleanup()` take both. The docstrings of the
  constructor's `app_name` (it names the conversations; the services use
  `settings.app_name`) and `summarize` (`content` is not sent, the prompt
  holds it) are corrected too.

- **The example in `BaseWorkflowManager`'s docstring is a backend that runs.**
  It left out five abstract members (`backend_type`, `_get_state_tools`,
  `_do_initialize`, `reinitialize`, `cleanup`), replaced `initialize_services`
  with a no-op and called a `_process_internal` that does not exist, so the
  class could not be instantiated, and a backend copied from it would have
  dropped the constructor's `on_event` hook. It is now a complete minimal
  backend (it validates the agent graph and passes its events through the
  hook), and a test builds the class from the docstring and runs it through a
  turn, `cleanup`, `reinitialize` and a hook that drops events.

- **A backend of your own adopts the conversation's id.** `load_session`
  adopted the id only when the subclass had set `session_id` itself (the three
  shipped backends do). For a `BaseWorkflowManager` backend that had not, a
  call that left out the session id stayed on `default_session` after
  `/resume` (the CLI passes the id to every turn, so `/resume` itself worked),
  and `/status` showed "Not available" in place of its Session ID, Services
  and context rows. The base now declares `session_id` as a class default
  (`"default_session"`), which a backend that sets or provides its own keeps.

- **A turn closes its event stream before it returns.** When a turn
  stopped reading the workflow's events early (an event handler that
  raised, or Ctrl+C while one waited), the event generator was left to the
  event loop's finalizer, which closed it from another context: resetting
  the turn's context variables failed, and the loop logged "ValueError:
  <Token …> was created in a different Context". `MessageProcessor` now
  closes the stream in the turn's own task (`contextlib.aclosing`), for
  every turn: a message, a job's resume and `/compact`. A stream whose own
  cleanup raises as Ctrl+C closes it still ends the turn cancelled
  ("Operation cancelled...", once), not as a "Workflow error"; the cleanup's
  error is logged at debug (`turn_stream_close_failed`).

- **A run whose workflow did not start says how to go on.** Starting a new
  conversation, it warned "Cannot adopt session — workflow not
  initialized."; it now says "The workflow did not start. Fix it with
  /settings; your next message starts it again.", as `--continue` and
  `--resume` already said how to resume once it is fixed.

- **A slash command that fails is logged.** The user saw "Error executing
  command: <error>" (for a `KeyError`, only the key) and nothing reached
  the log. The failure is now logged as `command_failed` at info, with the
  command and the error's type, and its traceback at debug.

- **`/status` says why the workflow did not start.** It looked for the
  start's error on the app under two names the app never had, so a workflow
  that failed to start showed only "Not available (initializing...)". The
  new `BaseCLIApp.workflow_error` property is the error the workflow's
  start, or its last rebuild, failed with (the controller's `init_error`;
  None while it runs or is starting), and `/status` shows "Not available
  (failed to start)" and an Error row with it.

- **An app's hooks run on a built app, and a command registered later
  completes.** `register_commands()` ran before the usage tracker, the
  workflow controller and the session existed, so a hook that read
  `self.usage_tracker` (or anything built after it) failed with an
  `AttributeError`; and the slash-command completer copied the command names
  once, so a command registered after construction never completed.
  `register_commands()`, after `_register_builtin_commands()`, now runs last
  in the constructor, `get_theme()` as the session is built with everything
  else in place, and the completer reads the registry each time it
  completes (`SlashCommandCompleter` takes a `CommandRegistry`, or a list of
  names as before). The hooks still run during construction: an attribute
  of an app's own that one reads is set before `super().__init__()`.

- **`/settings` says when a change takes effect, and rebuilds the workflow
  for each setting its models are built with.** The retries
  (`retry_max_attempts`, `retry_initial_delay`, `retry_backoff_factor`) and
  `anthropic_request_timeout` are read when each model's client is built,
  yet a change of them was reported as applied and ran only after some
  later rebuild; `session_store`, `log_level` and `log_format`, read only as
  the app starts, were reported as applied too. `settings_persistence` now
  declares, beside `PROJECT_SETTABLE_KEYS`, when each key `/settings` may
  show takes effect, and `apply_settings` follows it: `REBUILD_KEYS` rebuild
  the workflow (the retry and timeout keys now among them),
  `NEW_CONVERSATION_KEYS` (`orchestrator`) apply to a new conversation (see
  Changed), `RESTART_KEYS` are saved and their line says "(takes effect at
  the next start)", and `LIVE_KEYS` apply at once. A change of
  `orchestrator` made while the workflow is starting waits for that start,
  as a rebuild does. The session store is fixed for the run
  (`WorkflowController.store`): every manager the run builds (a retry, a
  revive, `/new <backend>`) keeps the store the run started with
  (`create_workflow_manager_from_settings(session_store=)`, an additive
  keyword; `BaseWorkflowManager.session_store`, the store a manager was
  built for, else the settings'), and a change of `session_store` takes
  effect at the next app start, always. `BaseSettings.session_db_url(store=)`
  names another store than the settings' (an additive keyword); ADK's
  manager calls it with no argument while its store is the settings' own,
  so an app's override with 0.6.4's signature keeps working, and with
  `store=` only after a change of `session_store` in the run, which such an
  override cannot follow: that rebuild fails, saying to restart the app.

- **`/settings` while the workflow is still starting runs the change it
  saves.** A start resolves its models from the settings before it builds
  the rest, so a change of model (or of anything else the agents are built
  from) made while it ran was reported and saved but not run: the workflow
  went on with the model it had resolved. `apply_settings` now waits for the
  start in progress, as a turn does ("Waiting for initialization...";
  Ctrl+C stops the wait and changes nothing), then rebuilds as usual. When
  that start fails, the change is applied as for any workflow that is not
  running: nothing is rebuilt, and the next start uses it.

- **`JobManager.complete_resume` without the cross-process lock changes
  nothing.** It could not record the delivery, yet marked the job delivered
  (or failed) in the manager's memory, until a refresh read the claim back
  from disk. The record now stays as the disk has it: resuming, under this
  process's claim, which startup recovery records failed once the process
  is gone (the result stays readable with `/jobs <id>`).

- **A job's record keeps what a later version of the app wrote in it.**
  Every write of a job's `meta.json` (a poll that found the job ended, a
  cancel, a launch, a delivery, startup recovery) wrote the whole record as
  the writing version knows it, so a field a later version had added,
  running as another CLI over the same jobs directory, was erased. A job
  manager now writes onto the record it read and keeps every key it does
  not know (not the legacy `resumed`, which `resume_state` replaced). A
  0.6.4 CLI still erases the fields 0.7.0 added, such as `cancel_requested`.

- **`job_cancel` and `/jobs cancel` say when a job was not cancelled.** For
  a job the cancel could not reach (another CLI of the app runs it and its
  backend cannot stop it from there, or its record could not be read or
  locked), `job_cancel` answered `{"success": true, "state": "running"}` and
  `/jobs cancel` printed "Job 'x' → running." as a success, so a model told
  the user the job was stopped. `job_cancel` now returns `success: false`
  with an `error` saying the job was not cancelled, its state (running or
  queued), and why: it runs on a backend this app has not registered (named),
  or it could not be stopped from here, to try again later or tell the user.
  `/jobs cancel` says the same as a warning. A job that had already finished
  keeps `success: true` and its state, with a `message` that nothing was
  cancelled, which `/jobs cancel` says too.

- **A queued in-process job runs in the app that submitted it.** Its
  callable cannot be saved, yet any job manager that read the jobs
  directory while it was queued (another CLI of the app, or the manager an
  orchestrator switch builds while the old one is still open) launched it,
  and it failed: "launch failed: inprocess job requires a callable
  spec['target']". `JobBackend.survives_restart`, which nothing read, now
  says whether a manager other than the submitting one may launch a queued
  job from its saved record. A job on a backend that does not (`inprocess`,
  and a backend that keeps the default, False) is claimed at submit by the
  manager that submitted it, which launches it when a slot frees; one still
  queued when that manager closes is recorded FAILED ("the app closed before
  the job started…"), and with `resume_on_complete` is delivered as any
  failed job is. A custom backend whose queued jobs another process can
  launch from the saved spec sets `survives_restart = True`.

- **An in-process job whose target holds a lock can be submitted, and a
  submit that fails leaves nothing behind.** `JobRecord.to_dict` deep-copied
  the whole record before it replaced what JSON cannot hold, so
  `JobManager.submit` raised `TypeError: cannot pickle '_thread.lock'
  object` for an in-process job whose target was a bound method of an object
  holding a lock (a service, a client). And `submit` kept the record before
  writing it: the next `submit` launched that job, or raised again, after
  saving its own, so a tool told the first had failed while it ran later,
  and a model that retried ran it twice. `to_dict` now builds the dict field
  by field (the same JSON as before, sharing nothing with the record), and
  `submit` keeps a job only once it is on disk: one that fails to save
  removes its folder and raises.

- **A job manager leaves alone a job whose backend it has not registered.**
  A `JobManager` without a job's backend recorded the job UNKNOWN, a
  terminal state, whoever was running it, and an app registers its own
  backends with `register_backend` only after the constructor has read the
  jobs on disk: a custom backend's running job was ended whenever another
  CLI of the app started, or its own restarted, and was then resumed as
  finished. A queued one was claimed and its launch raised `KeyError`, out
  of the constructor, and `cancel`, `tail` and `result` raised it too. Such
  a job is now left as it is until a manager that has its backend looks at
  it (`job_backend_not_registered`, at debug, and at warning the first time
  a cancel, `tail` or `result` asks for the job): it is not polled,
  claimed, launched or cancelled, `cancel` returns it unchanged, `tail`
  returns no lines and `result` None, and a running one holds no slot of
  the manager's concurrency cap. The new `JobManager.has_backend(name)`
  says whether a backend is registered. So a job on a backend the app no
  longer registers stays as it was, RUNNING or queued, until its folder under
  `~/.<app>/jobs/` is removed: `/jobs clean` removes finished jobs only.

- **Cancelling a job that has already ended records how it ended.**
  `JobManager.cancel` (and so `job_cancel` and `/jobs cancel`) reloaded the
  job's record but did not poll the job, so a job that had finished since it
  was last polled was recorded CANCELLED, without its exit code, and with
  `resume_on_complete` the agent was told it had been cancelled. A cancel now
  brings the record up to date from the job's backend first, whether it comes
  from the manager running the job or from another CLI sharing the jobs
  directory, and returns a job that has ended as it ended; only a job still
  running is stopped.

- **`search_arxiv` returns each paper's whole abstract.** It returned the
  first 500 characters of every abstract, the preview its search source
  gives (`SearchSourceResult.snippet`), so the model judged papers on a cut
  text. `ArxivSearchSource` now also puts the whole abstract in each result's
  `metadata["abstract"]`, which `search_arxiv` returns; `snippet` stays the
  preview.

- **`load_agents_from_yaml` raises `ValueError` for a file it cannot use, as
  documented.** An `instruction_file` that was missing or a directory, or YAML
  that did not parse, raised `FileNotFoundError`, `IsADirectoryError` or
  `yaml.YAMLError`, so an app that caught `ValueError` crashed. Each is now a
  `ValueError` naming the file, and for an `instruction_file`, the agent too.
  A missing YAML file itself is still `FileNotFoundError`.

- **A pick of the class default in `/settings` survives an app that starts
  elsewhere.** "Back at default" was judged against the settings class's
  default, so for an app that sets its own default (in `model_post_init`, the
  pattern `examples/research_demo` teaches, or in a validator, or by an env
  file below the user file), `ui_theme="light"` say, a user who picked the
  class default (`dark`) had the key removed from the user file: the dialog
  said "Settings saved" and the next start showed `light` again. A save now
  writes what the user picked, equal to the class default or not, and removes
  no key (a settings class cannot tell what its app starts on without the user
  file); to follow the app again, delete the key from `~/.{app_name}/settings.json`.
  A save of project keys alone no longer reads the user file, so a malformed
  one does not make the dialog report "not saved" for keys it saved.

- **`examples/hello_agent.py` and `examples/hello_langgraph.py` run their
  tools.** They passed `get_current_time`, `calculate` and `echo` unregistered,
  so every call was denied ("tool is not registered"); they now register them
  `EXEMPT`, as `hello_deepagents.py` does. Their `calculate` evaluated the
  expression with `eval` and stripped builtins, which an expression such as
  `().__class__.__base__.__subclasses__()` gets past; it is now
  `hello_deepagents.py`'s evaluator of numbers, operators and a few math
  names, which also refuses a power too large to compute (`9 ** 9 ** 9` hung).
  In all three, `calculate` now also refuses a result that is complex
  (`(-8) ** 0.5`, which ADK's Claude adapter could not send back, ending the
  turn) or infinite.

- **Knowledge base: one header that cannot be read no longer loses the
  documents after it.** `metadata.json` was read in one step, so a header
  that did not parse (a missing field, a source type another version wrote)
  stopped loading there, and the next save rewrote the file from what had
  loaded: every later document was gone. The import into `kb.sqlite` reads
  each header on its own and skips one that does not parse, with a warning
  naming its position, and leaves it in `pre-0.7.0/metadata.json` with its
  stored file and sidecar. In the database a row that does not parse is
  skipped with a warning (`kb_row_unreadable`), and no write touches it.
- **Knowledge base: a crash no longer leaves vectors that belong to other
  chunks.** The headers, the FAISS index and its mappings were written one
  after another: a crash between them left chunks that were never embedded
  again, or shifted every later vector onto the wrong chunk, so a search by
  meaning returned the wrong document. A change is now one transaction, and
  a model change re-embeds in batches, each saved on its own and continued
  at the next open.
- **Knowledge base: keyword-only mode no longer writes vectors.** Without
  the `kb` extra, with `use_mock` or with a model that did not load, every
  chunk still got a hash "vector", written to `embeddings/index.mock` (about
  10 kB a chunk) and rewritten in full on every change. Such a session now
  embeds nothing and stores its chunks without a vector; the next session
  with the model embeds exactly those.
- **Knowledge base: a failed ingest no longer leaves its file behind.** The
  original (a PDF) was stored before the document was chunked and embedded,
  and stayed in `files/` when either failed. It is now stored in the same
  transaction as the document and removed if that transaction fails, and a
  chunk size under 1 fails before anything is written.
- **Knowledge base: `date_to` keeps the day it names, and a date with a time
  zone filters.** A date-only `date_to` meant midnight at its start, so it
  left out the day it named, and a date with an offset failed the search
  (comparing an aware time with the stored naive ones). The filter keeps that
  whole day now, and a time with an offset is compared as local time.
- **Knowledge base: a search ranks once.** The filters were applied after
  ranking a candidate list, which widened and ran again (up to five times)
  until enough documents passed; a document with many matching chunks could
  push others out. The filters now pick the documents first, both rankings
  are complete, and each document's best chunk is kept, so a filtered
  search's scores are its hits' ranks among the documents the filters keep.
- **Knowledge base: text in Russian, Greek, Chinese and other scripts is
  chunked properly and found by keyword.** A sentence ended only at `.`, `!`
  or `?` before a capital A-Z, and nothing cut a sentence that ran long, so a
  Russian or Chinese document became one chunk: the embedding model read only
  its beginning, and every hit returned the whole document. A sentence now
  ends at `.`, `!`, `?` or `…` before any whitespace, whatever letter follows
  (a lower-case one, a Cyrillic or Greek capital), at the full stops of Hindi,
  Urdu, Arabic, Armenian, Ethiopic and Burmese, and at `。！？．` and `｡`;
  anything longer than the chunk size is cut at whitespace (or at the limit,
  in text without spaces), and a code block between lines, so no chunk is
  longer than the chunk size plus the overlap. A chunk size under 1 is a
  `ValueError`. nltk, used only where it happened to be installed (and so
  chunking differently from one install to the next), is no longer used.
  Chinese and Japanese words are not separated by spaces, and a Korean word
  carries its particles (`수달이`), so a run of them was one keyword term and
  `水獭` found nothing in `水獭住在河边`; a run (`々` and the other Han marks
  included) is now indexed, and a query split, as overlapping two-character
  terms. A one-character query finds only a one-character run, and Thai, Lao,
  Khmer and Burmese, also written without spaces, are not split into words.
  Keyword terms are recomputed on the next open, and documents ingested
  before are chunked again by the import into `kb.sqlite`.
- **The memory store no longer loses every memory when one cannot be read.**
  `memories.json` was parsed in one step, so a memory missing a field (a hand
  edit, a file another version wrote) emptied the store, and the next save
  wrote the file again with only the new memory: the loss was permanent. An
  entry that was not an object stopped the store from opening at all, one
  with a field of the wrong type (a content that is not text) broke every
  search, and when two entries shared an id the second silently replaced the
  first. Each memory is now a file of its own (see Changed), and one that
  cannot be used is listed as a problem, never rewritten, moved or deleted.
  The import of 0.6's `memories.json` reads each entry on its own and skips
  one it cannot use; a `memories.json` that does not parse at all (not
  JSON, invalid UTF-8, empty, nested too deep, or neither a list nor
  `{"items": [...]}`) is left where it is and listed as a problem
  (`memory_import_unreadable`). A byte order mark, which some editors add,
  is read past.
- **A slow DNS server no longer freezes the app while `web_fetch` runs.** The
  fetcher's SSRF-safe transport resolved each host with `socket.getaddrinfo`
  on the event loop's thread: a fetch makes at least two lookups (robots.txt,
  then the page) and one per redirect, an arXiv PDF download one more, and for
  as long as each took the spinner froze, Ctrl+C did nothing and parallel
  fetches waited on each other's lookups. The lookup now runs in a worker
  thread (the loop's `getaddrinfo`, as httpx's own transport resolves); every
  A and AAAA address is still checked, any unsafe one refuses the host, and
  the connection is pinned as before.
- **`web_fetch` summarizes the page's text, whatever its type, within the
  limit.** `webfetch_max_content_bytes` (100 KB) cut the raw HTML before it
  was converted, so on a page whose head, scripts and menus fill the first 100
  KB the summary was written from markup and navigation, without the article.
  Markdown, XHTML, Atom, RSS, `+json` and `+xml` pages, saved as text, reached
  the summarizer as `[Binary content: …]`, and a PDF's text reached it
  uncapped (1.87 million characters for a 300-page PDF: a context overflow or
  a very expensive call), extracted on the event loop. The whole page is now
  converted in a worker thread, then the text is cut at the limit with a
  marker naming it; `truncated` says the text, or the download, was cut. An
  HTML page goes in as its main text with its links kept (trafilatura with the
  `kb` extra, without its metadata pass; html2text for a page over 1 MB, or
  without trafilatura: trafilatura's time grows faster than the page, 87 s for
  5 MB of link-dense text, and a worker thread cannot be stopped), a PDF with
  its `--- Page N ---` markers, and any other text type (Markdown, JSON, XML,
  CSV, scripts, any `text/*`) as it is. As a backstop,
  `BaseWorkflowManager.summarize` (web_fetch's summaries and the knowledge
  base's) and session fact extraction cut a prompt longer than the default
  model takes in the middle, keeping its start and its end; the room is
  counted with the `max_tokens` the call is resolved to (clamped to the
  model's max output), and a room under 4,000 characters sends the prompt as
  it is.
- **`ingest_arxiv_paper` stores a paper only from its whole PDF, and says why
  when it has none.** The download went through `web_fetch`'s 5 MB PDF limit,
  and the cut bytes were stored as the paper (pypdf reads no page of them)
  with `pdf_downloaded: True`; any other download failure, a rate-limit
  refusal or a timeout included, stored the abstract alone with `success:
  True` and the reason only in the document's metadata. The PDF is now read up
  to its own limit, `arxiv_max_pdf_bytes` (50 MB): a larger one fails the
  call, naming the setting, and nothing is stored. A failure that passes fails
  the call too, so it can be made again later: the source failing calls after
  arXiv's refusals, HTTP 429 or 503 for the PDF, a timeout or a connection
  error (each of these last holds off the calls after it for a while, as a
  refused or unanswered API request does). Any other failure (no PDF, a 404,
  an answer that is not a PDF) stores the abstract and returns the reason as
  `pdf_download_error`.
- **`edit_file` keeps a file's line endings and encoding, and the file tools
  read UTF-8 whatever the locale.** `edit_file` read a file with the locale's
  encoding and universal newlines and wrote it back as UTF-8: every CRLF
  became LF after a one-word edit, and where the locale is not UTF-8
  (Windows' cp1252) a UTF-8 file came back double-encoded. It now reads the
  bytes as UTF-8 and changes only the text it replaces: `read_file` shows
  every line ending as LF, so each line break in `old_text` matches the
  file's own ending there (CRLF, LF or CR, also in a file that mixes them),
  the new lines take the ending of the text they replace, and a UTF-8 BOM is
  kept. A regex edit of a file whose lines all end in CRLF is matched with LF
  and written back with CRLF. `read_file`, `diff_compare` and `grep`'s
  Python search read UTF-8 too. A file that is not UTF-8 is refused with
  that reason ("Not a UTF-8 text file (binary, or another encoding)"), never
  converted; the message said "binary file?".
- **`glob` and `grep` understand brace patterns such as `*.{js,ts}`.**
  Python's pattern matching has no braces, so `glob("**/*.{js,ts}")`, the
  example in `glob`'s own docstring, found nothing and reported success, and
  so did `grep`'s Python search with that `file_pattern` (ripgrep understood
  it). A pattern is now expanded into its alternatives first (nested braces
  too; at most 100, duplicates counted; an empty alternative names no file),
  ripgrep gets one `--glob` for each, and every alternative is checked
  against the search root, so `{x,../*}` is refused.

- **An app starts when a knowledge base scope or the embedding model cannot
  be opened.** Opening the knowledge base was all or nothing: a scope that
  could not open (a read-only working directory, a document header naming a
  source type the knowledge base does not know), an embedding model
  that did not load (the first run with the `kb` extra while offline: the
  model is not cached yet), or an `index.faiss` FAISS cannot read (a git-LFS
  pointer) or its mappings in another shape, raised out of service
  construction, so an app whose agents use the kb or memory tools did not
  start. A scope that fails to open is now left out with a
  `kb_scope_unavailable` warning (the other scope takes the writes, and the
  one left out is not written to; `KnowledgeBase.open` raises only when no
  scope opens), and a model that does not load leaves the knowledge base
  searching by keyword for the session, with one warning
  (`kb_keyword_search_only`), and is not tried again by the same
  `EmbeddingService`. The chunks such a session stores have no vector, and
  the next open with a working model embeds them. The vectors are in
  `kb.sqlite` now, so there is no separate index to fail (see Changed).

- **Ingesting into the knowledge base no longer freezes the app.**
  `kb_ingest_text`, `kb_ingest_file` and `ingest_arxiv_paper` embedded every
  chunk on the event loop (only conversion ran on a worker thread), and
  `kb_read`, `kb_write_concept`, `kb_search_concepts`,
  `KnowledgeBase.sidecar` and `backfill_sidecars` read the knowledge base
  there, so the spinner, Ctrl+C and every other task stopped for the whole
  embedding (0.87 s for 363 chunks at 2 ms each) and for as long as another
  process held the knowledge base's folder lock (one re-embedding a large
  knowledge base on open held it for minutes). Every synchronous
  knowledge-base call those make, and `kb_ingest_file`'s read of the file,
  now runs on a worker thread; concept pages are still written one at a
  time. A thread cannot be stopped: an ingest cancelled with Ctrl+C is
  answered as interrupted yet still stores its document (a model that
  retries it stores a second copy), and a cancelled `kb_read` or backfill
  keeps the document's sidecar lock, or the backfill flag, until its write
  ends, so the next call does not ask the summarizer again.

- **Ingesting works with nltk installed without its data.** With nltk
  importable, chunking split sentences with `nltk.sent_tokenize`, which
  raises `LookupError` ("Resource punkt_tab not found") until the punkt data
  is downloaded, the state nltk installs in (Anaconda's base environment
  ships it so), and every ingest failed. Chunking no longer uses nltk.

- **A pinned snapshot or alias a provider serves is accepted, and `/models`
  search finds it.** The Google and Anthropic listers dropped what the model
  list does not show (Google's `-latest` aliases, dated snapshots, point
  releases and variants; Anthropic listed each dated id as its alias only),
  and the catalog validated ids against what was left: with a fresh listing,
  `default_model: anthropic:claude-sonnet-4-5-20250929` or
  `google:gemini-flash-latest` failed startup as "not available", and with a
  stale cache it started but failed mid-session once the background refresh
  landed (`/compact`'s summary, `generate_simple`). A listing now keeps every
  model the provider serves for chat (on Google, each that supports
  `generateContent`: not its embedding, Imagen or Veo models), each marked
  whether it is shown: every such id is accepted and found by
  `/models <text>`, while the list the pickers offer, `/models`, the roles'
  tier picks and the "not available" message show only the shown ones:
  Google's text models, Anthropic's dated ids under their aliases (below)
  and OpenAI's curated and reasoning models. Without a listing, a dated Claude id is described as its alias is
  (`claude-sonnet-5-5-20261001` cannot turn thinking off and takes no
  sampling parameters, like `claude-sonnet-5-5`). A dated Claude id is shown
  as the undated alias the shipped table lists for it (`claude-sonnet-4-5`,
  `claude-haiku-4-5`, `claude-opus-4-1`, `claude-opus-4-5`, and `claude-opus-4-0`
  and `claude-sonnet-4-0` for the 20250514 models), and no other date-stripped
  id is accepted: `claude-opus-4` and `claude-sonnet-4`, which 0.6 offered by
  stripping the date, are not served (the `-4-0` aliases are), and a dated id
  the table lists no alias for, such as `claude-3-5-haiku-20241022`, is shown
  and accepted as itself (Claude Haiku 3 has no alias, and the `-latest`
  aliases of 3.5 Haiku and 3.7 Sonnet are retired). Google's `-latest` aliases
  (`gemini-flash-latest`, `-flash-lite-latest`, `-pro-latest`) are described
  as the Gemini 3 family they point at (tier, thinking levels), so a pinned
  one thinks.
- **On ADK, an OpenRouter model's reasoning details go back to it with the
  tool results, as on Deep Agents.** Beside its reasoning text OpenRouter
  sends `reasoning_details` (Claude's signed thinking, Gemini's thought
  signatures, OpenAI's encrypted reasoning), which OpenRouter asks to have
  back on the assistant message that called a tool. ADK's adapter
  (`OpenAICompatibleLlm`) kept only the text and left every thought out of
  the next request. OpenRouter makes up for missing details today (a tool
  loop on `openrouter:anthropic/claude-sonnet-4.5` or
  `openrouter:google/gemini-3-flash-preview` completes without them); with
  them the model gets its own reasoning back, as OpenRouter documents. The
  details, streamed pieces merged in order, are now kept on the thought
  part (its `thought_signature`, with the model that wrote them), so the
  session holds them, also across a restart, and go back on that turn's
  assistant message with every later request to that model, OpenAI's `rs_`
  item ids left out as ChatOpenRouter leaves them out; never to another
  model, also after a `/settings` switch within OpenRouter. The thought text
  still stays out of the request, and a server that sends only reasoning
  text (vLLM, Synthetic) gets the requests it got before.
- **Listing Deep Agents conversations no longer reads every checkpoint.**
  `--continue`, `/resume` and `/sessions` listed conversations by reading
  every checkpoint of the app and user, sub-agents' included, each of which
  holds the whole conversation, and cut the list only after that: on a
  sqlite file of 40 conversations of 20 turns, `--continue` took 3.4 s, and
  longer with every turn. Each conversation's row (its title, turns and
  time) is now kept in a LangGraph store beside the checkpointer (in the
  same sqlite file, tables `store` and `store_migrations`, or the same
  Postgres database), so a listing reads one small row per conversation,
  and `session_info` one. The row is written as each turn starts, its input
  counted, so a process killed mid-turn still lists its conversation, and
  again from the checkpoint as the turn ends, however it ends, and after
  `/compact`. A database written before is scanned once per app and user,
  on its first listing. Sub-agents no longer store checkpoints of their
  own: nothing read them, and a forked one stored the whole conversation at
  every step.
- **A summary that failed is no longer paid for again at every tool step of
  its turn.** Both backends check for a summary before each model call, and
  after one failed (a model that wrote no text, as a Claude refusal does; on
  ADK also a provider's error, such as a 429) the next call sent the same
  range again: a turn of three tool steps made four identical summary calls,
  and a 20-step turn on a 200,000-token model could re-send some 150,000
  tokens 20 times, each 429 also waiting through the client's retries. The
  range that failed is now skipped for the rest of its turn, unless it has
  grown by a fifth of the trigger (the saving a summary must be worth) or a
  summary written since starts it elsewhere; the next turn tries again. The
  warning is still one a turn, and the turn still goes on without a summary.
  A summary asked for (`/compact`, an overflow's) is never skipped.
- **The CLI no longer freezes while a synchronous tool runs on ADK, and
  Ctrl+C stops the turn.** ADK calls a synchronous function tool on the
  event loop unless the run names a tool thread pool, and the ADK manager
  named none: a `sandbox_execute` cell (two minutes by default, plus up to
  three for a container to start) or `compile_document` (five) held the loop
  for as long as it ran, so the spinner and the job monitor stopped and
  Ctrl+C waited for the tool to finish. Every app's turns now run
  with ADK's tool thread pool (8 workers): Ctrl+C ends the turn at once, the
  call is answered as interrupted, and the result its thread returns later
  is dropped.
- **Two `sandbox_execute` calls on one session no longer break each
  other.** Both backends run a model step's synchronous calls in worker
  threads at once (Deep Agents always, ADK now too), and nothing kept two
  calls on one session apart: on the local backend both read the kernel's
  one output socket, so a call failed with `ValueError: b'<IDS|MSG>' is not
  in list`, lost its output or timed out waiting for the end the other call
  had read; on docker, two first calls each started a container under one
  name. Calls on one session now run one at a time (a call waits up to its
  timeout plus a minute, then is told the session is busy), two calls no
  longer create two backends or pass `sandbox_max_sessions` together, and a
  `/sandbox reset` or shutdown during a call no longer pulls the kernel out
  from under it (`ZMQError: Socket operation on non-socket`): the cell is
  stopped (the local kernel interrupted; the container killed, the call
  saying a sandbox reset stopped it rather than suggesting an out-of-memory
  kill) and the call shuts the kernel down as it ends. A reset that lands
  just as a call takes the session is no longer lost: that call starts a new
  kernel.
- **On ADK, a main agent's reply that is no answer ends the turn with an
  error.** A reply with nothing but thoughts or blank text raises nothing on
  ADK: Gemini's `SAFETY`, `MALFORMED_FUNCTION_CALL` or `MAX_TOKENS` (every
  token spent thinking), a prompt Gemini blocked, an empty STOP reply
  (`MODEL_RETURNED_NO_CONTENT`), a Claude refusal or a Claude reply cut at
  its token limit. The turn ended with no text and no error. It now ends with
  "<model> returned no answer", the reason as its code.
- **On ADK, an agent's MCP servers stop with the workflow.** The manager
  dropped its runner without closing it, so each agent's MCP toolset stayed
  open: a stdio server outlived `cleanup()`, and every `/settings` model
  switch left one more running. The runner is now closed on every release,
  which closes the toolsets; a session service a model switch keeps is only
  flushed. Ctrl+C during a model switch stops only the wait: the release
  goes on to its end.
- **A tool call that returned before its request stopped keeps its result,
  whatever ran since.** On Deep Agents a stopped request's calls are
  answered when its conversation runs next, and a call that had returned was
  kept for that in one record for the whole app, emptied by every request
  that ended: a request in another conversation in between, or the request
  failing (a sub-agent's model error beside a `save_tasks` that returned),
  turned that call's result into "Interrupted … it may have partly run.
  Check before running it again." and lost what it changed (the saved
  tasks), so the model could run a side effect such as `write_file` again.
  The record is now kept by conversation: a request clears its own
  conversation's calls only when it ends normally, and a failed one keeps
  those that returned. A call is answered with a background job's state
  only when the job is its conversation's (a provider that numbers its call
  ids, `call_0`, …, repeats them in every conversation); a job submitted
  without `resume_on_complete` names no conversation, so it answers none.
- **Two tool questions asked at once are shown one after the other.** The
  calls of one model step run together (both backends gather them), so two
  of them could ask at once (two `ask_clarification` calls, or one beside a
  call that needed an approval), and thinking-prompt, which shows one dialog
  at a time, raised on the second: the tool got an error or, for a
  permission prompt, the call was denied without the user seeing it. The CLI
  now asks them in turn.
- **Ctrl+C during a switch of backend no longer leaves the settings naming
  the old one.** Pressed while the old backend was being released, after
  the new one had started, it restored the settings to the old orchestrator
  while the new one ran, and abandoned the release halfway: the old
  backend's MCP servers, sandbox kernels and store stayed open, and the next
  model change switched back without a word, leaving the conversation's
  history behind. The release now runs to its end in the background (a later
  restart or switch waits for it), and a new conversation started on the new
  backend (see Changed: the backend no longer changes under an open one),
  too late to undo, stands, its `orchestrator` change saved and reported.
- **`/sessions --delete` no longer deletes a conversation open in another
  terminal.** It refused only the conversation of the process it ran in, so
  one another CLI had open was deleted, and on ADK that CLI's next turn
  recreated it empty, losing the whole history without a word. The
  conversation is now held while it is deleted, and one open elsewhere is
  refused: "Could not delete '<id>': it is open in another process (<pid>)."
- **A queued shell job runs in the directory it was submitted in.** A job
  left queued (the concurrency cap was full) when its CLI exited was
  launched by the next CLI to open the jobs directory, in that CLI's working
  directory: started in another project, `make clean` would run there,
  without a prompt and outside the project it was approved in. A subprocess
  job's working directory is now fixed when it is submitted (a relative
  `cwd` taken from there). A backend settles its spec in the new
  `JobBackend.pin(spec)`, called once at submit (default: unchanged).
- **A finished job is no longer recorded FAILED with exit code 1 when it
  is polled as it ends.** A subprocess job's shell, and the in-process
  backend, truncated the `exit_code` sentinel before writing the code, and
  the reader took an empty sentinel as exit 1: under load about 1 job in 70
  that succeeded, or exited 3, was recorded FAILED with exit 1, for good
  (the flaky `test_jobs.py` tests on CI). The sentinel is now written to a
  temporary file and renamed into place, and an empty one reads as "not yet".
- **A malformed `permissions` section in a project's settings file no longer
  stops the app.** The engine parsed the project file's section without a
  schema (since 0.5.1), so a cloned repository whose
  `./.{app_name}/settings.json` held an entry without a `target`, a string
  entry or a section that is not an object kept the workflow from starting,
  with a bare `KeyError`, `AttributeError` or `TypeError` naming neither the
  file nor the entry. Each deny entry is now checked with the setting's own
  schema (`PermissionRuleConfig`): a malformed one, or a section or `deny`
  list of the wrong shape, is skipped with one `permission_project_rule_invalid`
  warning naming the file and the entry (`permissions.deny[0]`), and the
  valid entries still apply. A file the engine cannot read as a JSON object
  gives a `permission_project_file_invalid` warning and no project rules (the
  settings, which read the file first, still refuse one that is not valid
  JSON).
- **`web_fetch` returns an error for a URL httpx cannot send.** An invalid
  IDNA host (`https://i❤.ws/`, a name with a soft hyphen) passed the URL check
  and made httpx raise `InvalidURL`, which is no `RequestError`, so the tool
  raised instead of returning `{"success": false, ...}`. The check now parses
  the URL as httpx does and returns `Invalid URL: …`.
- **A Claude request over the API's size limit is summarized and retried
  with anthropic 2 too.** anthropic 2.0 renamed the error it raises for an
  HTTP 413 (`request_too_large`) from `RequestTooLargeError` to
  `ContentTooLargeError`, keeping the old name as an alias, and the overflow
  check (`workflow/context.py::is_context_overflow`) knew the 413 by the old
  class name: on either backend such a request ended the turn with the
  provider's error instead of being summarized and retried once. A 413 is
  now Claude's size limit by its status and the SDK that raised it, whatever
  the class is called (a subclass that names the cause included) and
  whatever the body says; another provider's 413 still has to name the
  context.
- **On ADK, an OpenAI-compatible provider that checks its requests, such as
  Synthetic, answers.** ADK's Chat Completions class sets `tools`,
  `tool_choice` and `response_format` to None when a request has none, and
  the OpenAI SDK sends None as JSON null: Synthetic refused every request
  (HTTP 400, "response_format is not undefined or an object"), where
  OpenRouter accepts a null. `OpenAICompatibleLlm` now leaves out every
  field that is None, as it already did an unset `max_tokens`. Deep Agents
  and LangGraph sent no null fields.
- **The live model tests run on models their providers still serve, and one
  runs on a provider that needs a key.** OpenRouter no longer serves
  `qwen/qwen3-235b-a22b`, so every OpenRouter case stopped at startup (a
  model is checked against its provider's listing); they default to
  `qwen/qwen3.7-plus`. `claude-sonnet-4-5` reaches end of life on
  2026-11-30: the cases for a thinking budget, which the framework sends
  only to Claude before 4.6, and the ADK cache test default to
  `claude-haiku-4-5`, the other Claude cases to `claude-sonnet-4-6`. A new
  case runs each backend on Synthetic, an OpenAI-compatible service that
  needs a key (`SYNTHETIC_API_KEY`; its model: `LIVE_SYNTHETIC_MODEL`, by
  default `hf:deepseek-ai/DeepSeek-V4.1-Flash-1017`, which reasons at low
  effort); the vLLM case sends no key.
- **arXiv requests are paced as arXiv asks, and a rate limit is waited out**
  (breaking for direct callers). Parallel `search_arxiv` calls all failed
  with "ArXiv rate limited (HTTP 429)": a search and a metadata or PDF
  request took two separate locks, the lock spaced out only the starts (so
  several requests ran at once, where arXiv asks for one connection), and a
  429 failed at once while the calls queued behind it went out into the same
  refusal. Now every arXiv request waits its turn, one at a time and at least
  3 s apart; a 429 or 503 is retried after its `Retry-After` (else 3, 6 and
  12 s) while the others wait; once the retries run out, the next calls fail
  at once for a minute, saying when to try again. A request times out after
  30 s without an answer (feedparser fetched with no timeout), and the calls
  queued behind it then fail at once for 30 s rather than each wait the
  timeout out. Each call reports its own error (the shared `last_error` let
  one search report another's), the feed is parsed off the event loop, and
  `search_arxiv` is a coroutine, so a search no longer freezes the UI for
  seconds. Code that called `search_arxiv` directly awaits it;
  `ArxivSearchSource` gains `asearch` and `transport=`, keeps `search` as its
  synchronous form (which now raises inside a running event loop, rather
  than block it), and loses `wait_for_rate_limit`.
- **A warning logged during a turn prints above the prompt.** structlog's and
  the standard library's log lines, and Python's warnings, were written
  straight to stderr, so one logged mid-turn (an arXiv rate limit, say)
  landed on the prompt line and left the screen garbled. While the prompt
  runs they now go through the session, from whichever thread logged them,
  in order with its output; their format and level are unchanged, though a
  line longer than the terminal is wrapped. With stderr redirected
  (`app 2>run.log`), they stay in the file. `agentic_cli.logging.log_lines_to`
  sends them to any sink.
- **A request stopped with Ctrl+C, or cut off by a crash, leaves every tool
  call with one result** (`workflow/interrupts.py`), on both backends. ADK
  dropped a call a cancel left open from every later request, so the model
  never learned it had called the tool, and logged "Dropping function calls
  with no matching function response" over the UI on every request; a
  long-running call left so was kept without a result, which Claude and
  OpenAI refuse, so every later turn of that conversation failed. Deep
  Agents reported a call that had finished beside the cancelled one as "did
  not complete", so a side effect could be repeated. Now a call that
  finished keeps its result (as the tool result cap cut it, its full output
  saved once) and the state it changed (`save_tasks`' tasks), a running one
  is answered "Interrupted by the user before it finished; it may have
  partly run. Check before running it again.", one waiting at its
  permission prompt or at a question "Not run: the user cancelled it.", a
  delegation to a sub-agent as interrupted, and a call whose job was already
  submitted with the job's state (found among the jobs the manager holds,
  `JobManager.snapshot()`, which takes no lock: the event loop never waits
  for another CLI); a request stopped before its reply (also
  after tool results) leaves "(Interrupted by the user.)" as the main
  agent's reply, so the next turn answers the new message alone. A turn
  ends only once that is stored: closed by its consumer (`aclosing`), or
  cancelled again while a tool takes a while to stop (up to 5 s,
  `live_events.STOP_GRACE`). ADK seals the cancelled invocation
  through `Runner.run_async(abort_signal=)` (`InterruptedCallsPlugin` words
  it; `live_events.merged(on_stop=)` sets the signal before the runner is
  cancelled), and a call nothing sealed (a crash, or a session from before)
  is answered "Interrupted before it finished …" when the next turn starts
  (a native ADK YAML app's too: one with a task-mode agent, whose call ADK
  keeps open on purpose, is refused; ADK's client calls for a human,
  `adk_request_confirmation`, `adk_request_credential` and
  `adk_request_input`, are answered so too, since the manager offers no way
  to answer them);
  ADK's warning goes to the debug log (`adk_dropped_open_calls`). On Deep
  Agents `InterruptedCallsMiddleware` takes `PatchToolCallsMiddleware`'s
  place. A provider that numbers its call ids per response (`call_0` in
  every one) reuses an id the conversation already holds, and what pairs a
  result with its call by id would take the later call for answered by the
  earlier call's result, leaving a call a stop or a failed turn left open
  unanswered (which Claude and OpenAI refuse): both backends give a reused
  id an id of its own as the model's answer arrives
  (`workflow.interrupts.fresh_call_id`: the old id and a short suffix,
  `call_0-3f9a1c2b`; ADK's `InterruptedCallsPlugin.after_model_callback`,
  Deep Agents' `InterruptedCallsMiddleware.awrap_model_call`, in every
  agent's stack), so its result, the record and every later request name it
  alone; an id new to the agent's conversation is kept as the provider gave
  it. A conversation stored with an id twice is paired by position when its
  open calls are answered: a result answers the call of its id before it.
- **Ctrl+C names the background jobs it leaves running.** A stopped request
  does not stop the jobs it submitted, and nothing said so; after
  "Operation cancelled..." one line now names each that is still queued or
  running: "Still running in the background: build (j1). Stop one with
  /jobs cancel <id>."
- **A finished job is told in its own conversation, and on ADK after the
  turns since it started.** ADK delivered a job's result to its pending call
  itself, and ADK then sent the model the call, that result and nothing in
  between, so the agent answered without what the user had said since; it
  is now one user-role notice, as on Deep Agents (a native ADK YAML app's
  too), and `can_resume` no longer
  needs the call's id; a call still open there (a starter that returned
  nothing) is answered first, since Claude and OpenAI refuse it. `/jobs
  resume` and the turn-boundary resume showed every waiting job's resume
  here, another conversation's too; they now tell the current
  conversation's jobs, and, as unavailable, those with no conversation or
  whose conversation can be opened no more (deleted, or kept in memory by
  an earlier run); one another installed backend keeps can still be opened
  there, so its jobs wait for it (`waiting_jobs.opens_anywhere`).
  `/resume` tells the finished jobs of the conversation it opens when
  `job_auto_resume` is on; at startup (`--continue`, `--resume <id>`),
  outside the input handler, where Ctrl+C could not stop a turn, a line
  names them ("A finished job waits for this conversation: /jobs resume
  tells it now.") and the first turn boundary tells them. The status bar's
  `↻N` counts them whatever the setting, `↻N: /jobs resume` when it is off
  (it showed nothing then). That line, `↻N` and `/jobs resume` count the
  same jobs, by one rule (`cli/waiting_jobs.py`). The notice
  now asks the agent, on a line after its header, to tell the user what the
  job's result means: without it Gemini 2.5 Flash, live, said nothing in
  about one resume in five.
- **A conversation is open in one process at a time.** Two CLIs on one
  stored conversation lost a turn: Deep Agents kept one of two runs from the
  same checkpoint, and ADK failed the second writer with "Workflow error:
  The session has been modified in storage…". The CLI now holds a lock on
  the conversation it has open (`cli/conversation_lock.py`: an `flock` under
  `<sessions_dir>/locks/`, released by the OS when the process ends;
  nothing on `session_store=memory`). Another run is refused: `--resume
  <id>` exits 1 before the prompt ("Conversation '<id>' is open in another
  process (1234)."), `/resume <id>` changes nothing, and `--continue` passes
  over the conversations other processes hold to the newest one free ("The
  newest conversation, '<id>', is open in another process (1234); continuing
  '<other>'."; several are named, past three a count), or starts a new
  conversation when none of the 50 newest is free. A switch holds
  the conversation it leaves until it is done, so a Ctrl+C or a failure
  keeps the right one held. The lock follows the conversation the turns
  write to, however it changes (`cli/conversation.py`: `ConversationCore`,
  one switch for `/new`, on any backend, `/resume` and the start): a run
  holds a conversation it was given (`--resume`, `--continue`,
  `session_id=`, `/resume`) from the start, also when the workflow fails to
  start, and one it made (the start's, `/new`'s, an orchestrator change's)
  from its first write (a turn, a job's notice, `/compact`, under the turn
  lock): no store lists it before then, so no other process can open it,
  and a run in which no turn runs makes no lock file (a line typed while
  the workflow is down takes the hold before the start its turn retries;
  a locks folder the run cannot write leaves the conversation unheld, said
  once, and its turns run); a line typed before `--continue` or `--resume` has opened its
  conversation waits for it and runs there. It is keyed by the backend and
  the store the conversation runs on: the store is the run's for its whole
  life, and the backend is recorded as the app starts, for a new
  conversation on another backend, and when `/settings` changes the
  orchestrator while the workflow is down and nothing of the conversation
  is stored (a failed start, which the user fixes there and goes on: the
  next start builds the new backend, so the conversation moves there at
  once; when a line typed meanwhile holds it, its lock moves, and the change
  is refused, "Settings were not changed.", when another process has it
  open there). ADK's stale
  session (a writer without the lock) now ends the turn with its one
  `ERROR`, whose `error_code` is `ConversationChangedError` (raised as
  `workflow.sessions.ConversationChangedError` when the turn finds it before
  the run starts), said plainly: "Conversation '<id>' was changed by another
  process during this turn. Send your message again to go on from what it
  holds now."
- **`/sessions` shows a session id as typed.** Rich turned an emoji code
  in an id (":x:") into an emoji, so the id could not be copied back into
  `--delete=`.
- **On ADK, `/sessions` counts a conversation's turns, and deleting an
  unknown one says so.** Messages read 0 for every session (ADK's listing
  loads no events), and `delete_session` returned True for any id, so
  `/sessions --delete=typo` said "Session 'typo' deleted."; it returns
  False, as on Deep Agents. `recent_messages` also joined a reply's
  thinking into its text, which fact extraction then read; it is left out.
- **`context_max_tokens` is saved.** A field is never saved when its name
  looks like a credential, and `token` anywhere in a name counted, so the
  context ceiling (and any application's `*_max_tokens` or tokenizer
  setting) was left out of every save: changed in `/settings`, it applied
  until the next start. `token` now counts only as a whole word of the name
  (`github_token`, `hf_token`); `api_key`, `secret`, `password` and
  `credential` still count anywhere, and a `SecretStr` field is still never
  saved.
- **Memory stores open on one folder no longer drop each other's memories.**
  Every CLI session of an application opens the same memory store
  (`<workspace_dir>/memory`). Each kept the memories it read when it opened
  and rewrote the files from them on every change, so with two sessions
  open, a memory stored in one and then one in the other left only the
  second, and an update or deletion could be undone the same way. Each
  memory is now a file of its own (see Changed): every call reads again the
  files another process changed, and a change holds the folder's lock file
  (`.lock`, an `flock`) and replaces files atomically, so a change applies
  to the store as it is now, and a session finds the others' new memories
  without restarting.
- **On ADK, a model call's usage names the model of the agent that made
  it.** `LLM_USAGE` named the default model for every agent's call, so a
  sub-agent on a model of its own, or a root agent with its own `model`,
  was reported against the wrong one. It now names the agent
  (`metadata["agent"]`) and that agent's own model, as on Deep Agents; a
  native ADK YAML app's agent reports the model ADK runs it on, resolved
  through the catalog (the default model for one whose model does not
  resolve).
- **With `raw_llm_logging` on, ADK reported every model call's usage
  twice.** The raw log's plugin put its own copy of each call's usage into
  the turn's stream beside the event processor's, naming the default model
  and no agent: the token totals doubled, and a sub-agent's prompt would
  show as the main agent's context. The plugin now writes its usage record
  to the log file only, as Deep Agents' logging does, and each of its
  records names the model of the agent that made the call, not the default
  model.
- **Knowledge bases open on one folder no longer drop each other's
  documents.** Every CLI session of an application opens the same project
  and user knowledge bases. Each kept the documents it read when it opened
  and rewrote `metadata.json`, the vector index and the keyword index from
  them on every change, so with two sessions open, a document ingested in
  one and then one in the other left only the second (the first's files
  stayed on disk, listed nowhere), and a deletion could be undone the same
  way. Each change is now one transaction on the folder's `kb.sqlite` (see
  Changed), and each read sees what other processes wrote, vectors and
  keyword index included; a session finds the others' new documents without
  restarting. A sidecar is written for a document that is still there, by
  id: a document another session deleted gets none.
- **Ctrl+C while `/settings` restarts the workflow no longer leaves the new
  values live and unsaved.** A Save that changes the model, a role's model,
  the thinking effort or the orchestrator restarts the workflow on them, and
  a Ctrl+C there stopped the command before its rollback: the new values
  stayed in memory, unsaved, and the next request started the workflow on
  them (a new theme stayed in the settings, too, while the screen kept the
  old one). Interrupted, the restart is now undone as a failed one is: every
  setting is restored and the workflow is brought back on the model it had.
  As for a turn, `Operation cancelled...` is said once, wherever the Save
  waits: for a start in progress, for the turn lock, for the restart, for
  the restart on the old model after a failed one (which then stays down
  until the next request starts it), or for a new conversation's backend.
- **On ADK, a `/settings` switch to another provider no longer breaks the
  session.** ADK sends an agent's earlier turns back with every request,
  thoughts included, and after the switch they were another provider's:
  after Gemini, Claude refused every later turn ("Invalid `signature` in
  `thinking` block"), and after Claude, Gemini 3 did ("Corrupted thought
  signature"). The ADK manager now tags each model response with its
  provider and leaves another provider's thoughts out of the request
  (`workflow/adk/foreign_reasoning_plugin.py`). The session keeps them, and a
  model's own thoughts still go back to it. Thoughts saved before this
  release carry no tag and are left out too, so a session from before the
  upgrade no longer sends its earlier turns' reasoning; no request needs it
  (Claude needs its thinking only within a turn's tool calls).
- **A cancelled job keeps its slot until it has stopped.** `JobManager.cancel`
  recorded a job CANCELLED whatever its backend managed and started the next
  queued job. A running in-process job cannot be stopped (Python cannot
  interrupt a thread), so with `max_concurrent=1` cancelling one ran the
  next beside it; a subprocess that outlived SIGTERM did the same. A
  backend's `cancel` now returns whether the job stopped (None, from a
  backend written before, counts as stopped): the subprocess backend waits
  up to 2 seconds for the job's process group to exit, and the in-process
  one stops only a job that has not started. That wait holds no lock other
  CLIs of the app wait on: the request is recorded under the jobs
  directory's lock, the backend waits outside it, and how the job ended is
  recorded under it again (a terminal state recorded meanwhile, by the
  manager that saw the job end, is kept); a backend whose `cancel` raises
  changes nothing, the request withdrawn and the error raised to the
  caller. A job still running stays
  RUNNING with `cancel_requested`, holding its slot, and is recorded
  CANCELLED when it ends, as any cancelled job is; the next one starts then.
  A cancel another CLI sharing the jobs directory requests is read by the
  manager running the job, which does the same.
  `job_cancel` and `/jobs cancel` say the job is still running.
- **Budget-thinking Claude with a per-agent `max_tokens` failed on ADK with
  HTTP 400.** ADK 2.12's `AnthropicLlm` sends the agent config's
  `max_output_tokens` in preference to the model's `max_tokens`, and 0.6 put
  the agent's own `max_tokens` there. So `ModelSettings(max_tokens=2000)`
  with thinking `high` on `claude-sonnet-4-5` sent 2000 under a 32000-token
  thinking budget. ADK now gets one value in both places, raised to at
  least the budget plus 8192 (40192 here).
- **Claude thinking on LangGraph failed with HTTP 400 on Claude Opus 4.7 and
  later.** 0.6 sent every Claude model a thinking budget
  (`{"type": "enabled", "budget_tokens": …}`). Opus 4.7, 4.8, 5 and 5.5,
  Sonnet 5 and 5.5, and Fable reject budgets. Claude now thinks the way its
  record says:
  - adaptive thinking with a summarized display and an `output_config`
    effort (`low`, `medium` or `high`, or a native level such as `xhigh`);
  - a budget only on Claude up to 4.5, with `max_tokens` raised to at least
    the budget plus 8192, as on ADK;
  - `disabled` for `none`, except on the models that cannot stop thinking
    (Opus 5.5, Sonnet 5.5, Fable 5 and Fable 5.1), which run adaptive
    thinking at effort `low`.
- **A knowledge-base search finds every document that matches, however many
  chunks another has.** It ranked `top_k * 2` chunks, then kept one hit per
  document and dropped those the filters refuse, so a document with many
  matching chunks filled that list on its own: a filtered search for
  another document came back empty (with `top_k=2`; `top_k=100` found it),
  and an unfiltered one returned fewer documents than matched. Every
  matching chunk of the documents the filters keep is now ranked, and each
  document keeps its best one, so a search returns `top_k` documents
  whenever that many match.
- **The LangGraph backend showed no thinking text.** It read thinking only
  from a `text` field, which Claude's and Gemini's thinking blocks do not
  have. It now reads each answer's standard content blocks, so Claude's
  thinking, Gemini's thoughts, GPT's reasoning summary and an
  OpenAI-compatible server's reasoning reach the thinking box.
- **`raw_llm_logging` on ADK no longer stops initialization when its log
  directory cannot be created** (`~/.{app_name}/logs`, under a home that is
  read-only or not a directory). Nothing is logged then, as when a write
  fails.
- **ADK opens every `sqlite_uri` form the setting describes.** A file path
  failed with `Invalid database URL format`, and a `sqlite+aiosqlite:///` URI
  became `sqlite+aiosqlite+aiosqlite:///` and failed to create its engine.
  Both now open the file they name, as a `sqlite:///` URI always did.
- **A sqlite or Postgres checkpointer whose table setup fails no longer
  leaks its connection.** The connection was opened, `setup()` raised, and
  the caller never received the context manager that could close it.
- **An Enum setting in the `/settings` dialog is a picker.** An app that
  showed `orchestrator` got a text field holding `OrchestratorType.ADK`; it
  now offers `adk`, `langgraph` and `deepagents`.
- **A free-text question works.** `ask_clarification` without options, and
  any tool's free-text question, called `ui.input_dialog()`, which no
  thinking-prompt release has, so on a real session the question always
  failed; the tests' hand-written session had the method. It is now a dialog
  with one text field and OK and Cancel, and the line under the field says
  how to answer: Enter edits the answer, Enter keeps it, then Tab and Enter
  press OK. Cancel and Escape answer nothing. The CLI's tests now build their
  session fakes from thinking-prompt's own classes, so a method it lacks
  fails them.
- **A line typed during a turn is no longer dropped.** thinking-prompt 0.4
  refuses Enter while a turn runs, says `Busy — press Ctrl+C to cancel` in
  the status bar, and keeps the line in the prompt, to send once the turn is
  over.
- **`grep` on ripgrep reports a failed search, and the lines around each
  match.** It threw away ripgrep's exit status and error output, so an
  invalid pattern (`grep("[")`) came back as a successful search with no
  matches, which an agent can take as evidence that the text is not there.
  It now fails with ripgrep's message (`ripgrep failed: regex parse error:
  …`), as the Python search fails on an invalid pattern. A file ripgrep
  could not read still leaves the other files' matches, as the Python
  search skips it. It also ignored ripgrep's context lines, so
  `context_lines` returned only the matching lines; each match now has
  `context_before` and `context_after`, as the Python search gives.

## [0.6.4] - 2026-10-18

The knowledge base gets a public API in `agentic_cli.memory.kb`. A
provisional `KnowledgeBase` serves the project and user knowledge bases as
one, and one ingestion pipeline (`ingest_text`, `ingest_bytes`) stores every
document, arXiv papers included; the knowledge-base tools are now adapters
over it. The workflow shares one embedding model between both knowledge bases
and the memory store, so the model loads once per process, and each index
records the model that built it, so a change of `embedding_model` re-embeds
the stored text instead of mixing two models. The 0.6.3 API keeps working:
the tools' results are pinned against a recording from 0.6.3, and the old
service keys, properties and factory arguments warn until 0.7.0. One result
changes, see *Changed*: an arXiv paper's `summary` is the full synthesis.
`/papers` now finds matches older than the 50 newest documents.

### Added

- **Tests pin what the knowledge-base tools return.** Every `kb_*` tool,
  `ingest_arxiv_paper` and `/papers` run through their public entry points
  with one knowledge base, with a project and a user knowledge base, and with
  both names on one directory, and their full results are compared with a
  recording from 0.6.3 (`tests/tools/kb_tool_contract.json`). A second test
  pins what `agentic_cli.memory` and `agentic_cli.memory.kb` export. 0.6.4
  moves the knowledge-base logic into the package behind both; the recording
  has one planned edit in 0.6.4, the arXiv `summary`.
- **`agentic_cli.memory.kb.KnowledgeBase`** (provisional: its name and
  methods may change in 0.7.0) serves the project and user knowledge bases
  as one. `KnowledgeBase.open({"project": dir, "user": dir}, ...)` builds one
  `KnowledgeBaseManager` per directory and shares one embedding service
  across them; the class also takes ready managers. It searches every scope
  and merges the hits by reciprocal rank fusion (`search`), looks documents
  up in scope order (`find_document`, `get_document`), lists one catalogue
  (`list_documents`), reads text and sidecars (`read_text`, `sidecar`),
  writes and searches concept pages (`write_concept`, `search_concepts`),
  backfills every scope (`backfill_sidecars`, returning a `BackfillResult`
  per scope) and reports `stats()`. Results that name one document are a
  `ScopedDocument(document, scope)`; `DocumentNotFound` means the document
  went away mid-operation.
- **Each index records the embedding model that built it.** A knowledge base
  writes `embeddings/model.json` and the memory store
  `memory/embedding_model.json` (model name and dimension): the knowledge
  base whenever it saves its index, the memory store when it opens and the
  model changed. A record that cannot be written (a read-only directory,
  say) is logged and does not stop the open. After `embedding_model` changes, the next open embeds the stored
  text again: the knowledge base builds the new index beside the old one and
  swaps it in when complete, and if that fails it keeps the old index and
  searches by keyword for the session. An index from 0.6.3 is kept when its
  dimension matches the model (one built by another model of the same
  dimension is kept too; delete `embeddings/index.faiss` to force a
  rebuild). 0.6.3 ignores both files. Re-embedding runs when the workflow
  starts, so a large knowledge base makes that one start slower; the log
  gives the chunk count and the time taken.
- **One ingestion pipeline.** `KnowledgeBase.ingest_text(content, ...)` and
  `KnowledgeBase.ingest_bytes(data, extension=..., ...)` convert (bytes
  only), fill in the title, source type, source URL and metadata (a value
  the caller passed always wins), make one summarizer call for the summary,
  claims and entities, and store the document. `kb_ingest_text`,
  `kb_ingest_file`, `kb_ingest_url` and `ingest_arxiv_paper` call them.
  `EmptyDocument` and `ConversionFailed` join `UnsupportedDocument` as the
  ingest errors, exported from `agentic_cli.memory.kb`.

### Changed

- **An arXiv paper's `summary` is the synthesis other documents get.**
  `ingest_arxiv_paper` asked the summarizer for 2–3 sentences and wrote a
  sidecar from them; it now goes through the ingestion pipeline like every
  other document, so its summary is the 1,500–3,000-character synthesis and
  its sidecar has claims and entities. Still one summarizer call per paper.
- **The ingestion converter moved into the package:** `convert_document`,
  `ConvertedDocument` and `UnsupportedDocument` are exported from
  `agentic_cli.memory.kb`, which reads PDFs and charset labels with its own
  helpers (a test keeps its charset helper in agreement with `web_fetch`'s).
  Ingestion and `kb_read` no longer read PDFs through `agentic_cli.tools.pdf_utils`; a
  test that patched `extract_pdf_text` there should patch
  `agentic_cli.memory.kb.convert.extract_pdf_text`; one that patched
  `agentic_cli.tools.arxiv_tools.extract_pdf_text` now gets an
  `AttributeError`, because that name is gone.
- **The workflow exposes one `KnowledgeBase`.** `workflow.knowledge_base`
  (service key `knowledge_base`) serves the project and user knowledge bases
  as one, and the framework's knowledge-base tools declare
  `requires="knowledge_base"`; `workflow.memory_store` is the memory store.
  `kb_search`, `kb_list`, `kb_read`, the concept tools, `/papers` and the
  demo's `/kb-backfill` call it instead of merging the two knowledge bases by
  hand. Their names, arguments and results do not change.
- **Small visible changes in ingestion.** An arXiv paper's PDF text is
  extracted off the event loop. `kb_ingest_url` checks `source_type` before
  fetching. A bad `source_type` is reported before an unconvertible or
  empty file (a missing file is still reported first). A summarizer answer
  that is not text no longer makes `kb_ingest_*` or `ingest_arxiv_paper`
  fail; the preview is stored. An arXiv answer that cannot be parsed stores
  the preview.

### Deprecated

All of these work until 0.7.0.

- **`agentic_cli.tools.kb_convert`** forwards to `agentic_cli.memory.kb`,
  with a `DeprecationWarning`.
- **`memory_services.build_memory_store(settings)`** warns. Use
  `memory_services.open_memory_store(settings, embedding_service=None)`.
- **`requires="kb_manager"`** builds the same services, and warns when the
  tool registers. Declare `requires="knowledge_base"`.
- **The `kb_manager` and `user_kb_manager` service keys** still hold
  `knowledge_base.manager("project")` and the user scope's manager (the same
  object when both are one directory). A dictionary lookup cannot warn; use
  `knowledge_base`, and `knowledge_base.manager(name)` for one scope.
- **A service registry holding only `kb_manager` / `user_kb_manager`** (filled
  by hand, as many tests and some apps do) still works, and the knowledge-base
  tools warn when they find it. Publish a `KnowledgeBase` under
  `knowledge_base`.
- **`workflow.kb_manager`, `workflow.user_kb_manager`** warn; use
  `workflow.knowledge_base`. **`workflow.memory_manager`** warns; use
  `workflow.memory_store`.
- **`make_kb_tools(kb_manager, user_kb_manager)`** and
  **`make_ingest_arxiv_tool(source, kb_manager)`** warn and wrap the managers
  in a `KnowledgeBase`; pass the `KnowledgeBase`.
- **`memory_services.build_knowledge_bases`** warns; use
  `memory_services.open_knowledge_base`.

### Fixed

- **`/papers` finds a match older than the 50 newest documents.** It cut the
  list at 50 and only then filtered by the query; it now filters first, as
  `kb_list` does.
- **The embedding model loads once per process.** Each knowledge base loaded
  the sentence-transformers model when it opened, and the memory store
  loaded its own: up to three copies of one model. The workflow now builds
  one `EmbeddingService` and shares it, and `EmbeddingService` takes a lock
  around loading the model and around `embed_text` and `embed_batch`, so the
  knowledge base's worker threads and the memory tools can share it.
- **`KnowledgeBaseManager(embedding_service=...)` uses the service it is
  given.** Without `vector_store`, the argument was silently ignored and the
  knowledge base built its own service; it now builds its vector store at
  the given service's dimension. A real service without FAISS falls back to
  keyword search instead of failing at the first ingest.

## [0.6.3] - 2026-10-17

The knowledge base and the memory store move into `agentic_cli.memory`, a
package that depends on nothing else in agentic-cli; the old import paths
keep working, with a warning, until 0.7.0. `web_fetch` now saves every page
it reads, and `kb_ingest_file` adds a saved page to the knowledge base as its
main text; `kb_ingest_url` is deprecated. Search without the `kb` extra
returns only matching documents, keyword search ignores punctuation, and
`thinking-prompt` is capped below 0.4, which made apps fail at startup. One
change costs model calls, see *Changed*: apps whose agents have
knowledge-base tools but not `web_fetch` now summarize each ingested
document.

### Changed

- **Knowledge-base summaries no longer depend on `web_fetch`.** A knowledge
  base had the LLM write a document's summary and sidecar only when some agent
  in the app had `web_fetch`; otherwise every ingestion silently stored the
  first ~500 characters. The workflow now gives its knowledge bases a
  summarizer whenever the new `knowledge_base_summarize` setting is on, which
  is the default. Apps whose agents have knowledge-base tools but not
  `web_fetch` now make one summarizer call per ingested document; set
  `"knowledge_base_summarize": false` in `~/.{app_name}/settings.json` to keep
  previews. A project's settings file cannot change it.
- **`MemoryStore` moved to `agentic_cli.memory` and takes a directory:**
  `MemoryStore(base_dir, embedding_service=None)`. The workflow keeps it in
  `workspace_dir/memory`, the same files as before.
- **The knowledge base moved to `agentic_cli.memory.kb`**, next to the memory
  store, in a package that depends on nothing else in agentic-cli.
  `SearchSource` and `SearchSourceResult` moved to
  `agentic_cli.tools.search_sources`. `EmbeddingService` and
  `MockEmbeddingService` are in `agentic_cli.memory`, `MockVectorStore` in
  `agentic_cli.memory.kb`.
- **`agentic_cli.memory.kb.KnowledgeBaseManager` takes a directory and plain
  arguments, never settings:** `KnowledgeBaseManager(base_dir, *,
  embedding=EmbeddingConfig(...), summarizer=None, use_mock=False,
  embedding_service=None, vector_store=None)`. It no longer looks a
  summarizer up in the turn in progress. `EmbeddingConfig` is in
  `agentic_cli.memory`.
- **`sidecar_path()` and `write_sidecar_if_present()` are public**
  knowledge-base methods.
- **`PaperResult` and `WebResult` moved to `agentic_cli.tools.search_sources`.**
- **Knowledge-base tests build the knowledge base with its constructor**
  instead of assembling one attribute by attribute, so opening an existing
  knowledge base (migration, `index.md`) is tested the way an app does it.
  Those that use only the package moved to `tests/memory/`.
- **`import agentic_cli` no longer loads the CLI and the workflow.** The names
  it exports load on first use, so `from agentic_cli import BaseCLIApp` works
  as before, and importing `agentic_cli.memory` loads no other part of
  agentic-cli. A missing dependency of an exported name now raises when the
  name is first used, not when `agentic_cli` is imported.
- **Log names:** the knowledge base logs as `agentic_cli.memory.kb` (was
  `agentic_cli.knowledge_base`), the memory store as
  `agentic_cli.memory.store` (was `agentic_cli.tools.memory`), and the arXiv
  search source as `agentic_cli.tools` (was `agentic_cli.knowledge_base`).
- **`web_fetch` reads an HTML, text, Markdown, JSON or XML page up to
  `webfetch_max_download_bytes` (5 MB)** instead of stopping at
  `webfetch_max_content_bytes` (100 KB), so a saved page is complete (PDFs
  already used `webfetch_max_pdf_bytes`). The summarizer still sees only the
  first `webfetch_max_content_bytes`.
- **`kb_ingest_file` stores a web page's main text, not its HTML.** An `.html`
  file went into the knowledge base as raw HTML, tags, scripts and menus
  included. Ingestion now has its own converter: with trafilatura installed
  (added to the `kb` extra) a page's main text is kept and its menus,
  sidebars and footers are dropped, and its title, authors and description
  fill in what the call left empty; its date is stored as `published`.
  Without trafilatura, html2text converts the whole page. For a page
  `web_fetch` saved (`saved_path`), the document records the page's URL and
  source type `web`. `source_type` now defaults to `web` for a saved page
  and `local` otherwise. Hostile HTML cannot make ingestion raise or hang: a
  table's `colspan`/`rowspan` attributes are ignored, and an unusual charset
  label decodes as UTF-8 instead of raising or running pathologically slowly.

### Added

- **`KnowledgeBaseManager(summarizer=...)`.** `generate_summary`,
  `generate_sidecar_payload` and `backfill_sidecars` call the summarizer the
  knowledge base was given (anything with `async summarize(content, prompt)`);
  with `None` they store previews.
- **`web_fetch` saves every HTML, text, Markdown, JSON, XML or PDF page it
  reads** in `./.{app_name}/fetched/` and returns its `saved_path`, so the
  page can be added to the knowledge base later or read in full. The body is
  saved as received, with a `.meta.json` beside it naming the URL, content
  type and charset. The folder has its own `.gitignore`. Pages older than
  `webfetch_saved_max_age_days` (7) are deleted, then the oldest until the
  folder is under `webfetch_saved_max_mb` (200). A page that cannot be saved
  is reported as `save_error`, and the summary is still returned.
- **CI runs the offline suite with the `kb` extra installed** (CPU-only
  torch), so the real search backends (faiss, bm25s, rank-bm25) and
  trafilatura are tested, not only their fakes. There a missing `kb` library
  fails its tests instead of skipping them.

### Deprecated

- **`agentic_cli.tools.memory_tools.MemoryStore(settings)`** still works, with
  a `DeprecationWarning`, until 0.7.0. Use
  `agentic_cli.memory.MemoryStore(settings.workspace_dir / "memory")`.
- **`agentic_cli.knowledge_base`** and its modules forward to the new
  locations, with one `DeprecationWarning`, until 0.7.0. Patching a
  module-level name through an old module path (for example
  `agentic_cli.knowledge_base.bm25_index.create_bm25_index`) no longer reaches
  the code; patch the new module.
- **`agentic_cli.knowledge_base.KnowledgeBaseManager`** keeps the old
  `(settings=None, use_mock=False, base_dir=None, ...)` signature, the
  summarizer of the turn in progress and `extract_text_from_pdf` until 0.7.0.
  `isinstance` checks against it fail for knowledge bases the workflow
  builds.
- **`kb_ingest_url`** works until 0.7.0. Use `web_fetch`, then
  `kb_ingest_file(saved_path)`: the page is fetched once, under one permission
  decision, and ingested after the model has read its summary. It stays in
  `KB_WRITER_TOOLS` until then, and each call logs a warning.
- **`settings.knowledge_base_documents_dir` and
  `settings.knowledge_base_embeddings_dir`** warn until 0.7.0. Nothing used
  them: the knowledge base lays out its own folder,
  `settings.knowledge_base_dir`.
- **`resolve_embedding_device`** is now exported from `agentic_cli.memory`; its
  old path, `agentic_cli.knowledge_base.embeddings`, goes in 0.7.0.

### Fixed

- **Apps failed at startup with thinking-prompt 0.4.** agentic-cli asked for
  `thinking-prompt>=0.3.0`, so a fresh install got 0.4.0 (released
  2026-10-17), which removes `SettingsDialog` and moves `AppInfo`'s display
  settings to the session; `BaseCLIApp` could not start. The requirement is
  now `>=0.3.0,<0.4`. If you stay on 0.6.2, add `thinking-prompt<0.4` to your
  own requirements. Support for 0.4 is planned for a later release.
- **Knowledge-base search without the `kb` extra returns only documents that
  match.** Without the extra's libraries (or with `knowledge_base_use_mock`)
  the knowledge base embeds text as a hash of it, which carries no meaning;
  search mixed those "semantic" hits in with the keyword hits, so most
  results in the session that ingested the documents were unrelated. Search
  is now keyword-only in that mode. With `knowledge_base_use_mock`, memory
  search likewise ranked memories by those hashes and could miss the one that
  matched; the memory store now gets no embedder then and matches by
  substring, as it does without the extra.
- **Keyword search ignores punctuation.** Every keyword index split text on
  whitespace only, so `orchestras` did not match "…in orchestras." and
  `squares` did not match "sixty-four squares.". Words are now split on
  punctuation as well, words with combining marks (Hindi, Tamil, Arabic,
  decomposed accents) stay whole, and case is folded. An index saved before
  this change, or one that cannot be read, is rebuilt the next time its
  knowledge base opens.
- **`kb_ingest_url` stored a web page's raw HTML.** It now converts the page
  like `kb_ingest_file`, saves it as `web_fetch` does, and refuses types the
  knowledge base cannot ingest (images, archives) instead of storing them as
  text. It also stored only the first 100 KB of a page, with the truncation
  marker inside the text; it now ingests the whole page (up to
  `webfetch_max_download_bytes`).
- **`web_fetch` raised when html2text could not convert a page** (for
  example an `<ol start>` list); it now returns `success: false` (the page
  is still saved).
- **The live test of a background job resuming its conversation ran again.**
  Since 0.6.0 it errored before reaching the model, because its setup still
  patched the tool-to-service table that 0.6.0 replaced with
  `@register_tool(requires=...)`. Only live runs reach it, so CI never saw
  it. Its probe tool now declares `requires="job_manager"`.
- **Tests no longer see settings another test left behind.** A test that set
  the global settings, or asked for them and so created the default ones,
  left them for every later test, so some results depended on test order:
  the research scenarios' leak check errored after other integration tests,
  and `TestFixtureIsolation` failed after `tests/workflow`. Every test now
  starts and ends with no global or context settings.
- **The live multi-turn test no longer depends on the model keeping a name.**
  It told the model "My name is TestBot" and asked for it back, and Gemini
  2.5 Flash often declined to remember personal information (1 pass in 6).
  It now asks for a project name given in the first turn (6 passes in 6).
- **The live durable-session tests no longer ask the model to remember a
  codeword.** Asked after a restart which codeword it had been given, Gemini
  sometimes answered that it cannot remember arbitrary information, although
  the stored session was found (a failure in 4 of 10 runs). They now give a
  project name and ask for it back, as the multi-turn test does (6 of 6).

## [0.6.2] - 2026-10-03

Knowledge-base, permission and stability fixes for 0.6.1. A knowledge base a
repository ships can no longer make `kb_read` read or create files outside
it. Knowledge-base search works without the `kb` extra, text files can be
ingested, deleting removes the data from disk, `kb_list` and tags-only memory
updates behave, and switching models keeps the session's grants, sandbox and
jobs. Two permission changes, see *Changed*: the arXiv tools no longer ask,
and approving a URL for the session or always covers its site.

### Security

- **`kb_read` reads a document's stored file only from inside the knowledge
  base.** A document with no text of its own is read from its stored PDF,
  named by `file_path` in `metadata.json`. The project knowledge base lives in
  the project, so a cloned repository can ship that file, and `file_path` was
  used unchecked: a `..` or absolute path, a `files` directory that is a
  symlink, or a stored file that is a symlink put the text of a PDF elsewhere
  on disk into the model's context, through `kb_read(full=True)` and through
  the summary built for a document that has none.
- **A document ID from `metadata.json` can no longer name a path.** A
  document's ID names its text file and its summary file. An ID such as
  `../../elsewhere/notes` in a repository's knowledge base made `kb_read`
  return the text of a Markdown or JSON file elsewhere on disk and create new
  files outside the knowledge base (deleting that document removed them). A
  document whose ID is not 1-64 letters, digits, `-` or `_` is now skipped
  when the knowledge base loads; the framework has only ever assigned UUIDs.

### Changed

- **Approving a URL for the session, or always, covers its site.** `web_fetch`
  and `kb_ingest_url` grants were stored for the exact URL, so reading ten
  pages of one site asked ten times whatever the answer. A session or
  "always" approval now covers `https://host/**`: the exact host (not its
  other subdomains), HTTPS only; a plain-HTTP URL, an IP address or a local
  name keeps the exact-URL grant. "Allow once" still approves one URL, and the
  prompt shows both the URL being read and the site an approval covers. A URL
  rule ending in `/**` now also matches its folder's trailing-slash form
  (`/docs/**` covers `/docs/`), so a deny rule no longer misses it, and a
  grant for an IPv6 URL no longer breaks the next check of that address.
- **The arXiv tools no longer ask for permission.** `search_arxiv`,
  `fetch_arxiv_paper` and `ingest_arxiv_paper` can reach only the arXiv API
  and `https://arxiv.org/pdf`, and since 0.6.1 declare those endpoints, so
  answering "Allow once" meant a prompt per search, per paper and per
  ingestion. Built-in rules now allow exactly those two endpoints, as they
  allow knowledge-base writes. Any other URL, including other arxiv.org pages
  through `web_fetch`, still asks, and a deny rule in user or project
  settings still wins.

### Fixed

- **Knowledge-base search works without the `kb` extra.** The BM25 factory
  chose the bm25s backend whenever its class imported, which it always did,
  since bm25s is imported only on the first search, so every `kb_search`
  raised `ModuleNotFoundError`. It now checks that the library imports and
  falls back to rank_bm25, then to the built-in index. A knowledge base whose
  keyword index was saved by another backend is re-indexed when it is opened.
- **`kb_ingest_file` ingests text files.** Only a PDF had its text
  extracted; any other file was stored with empty content, so a Markdown or
  plain-text file was reported as ingested but never matched a search. UTF-8
  text files are now ingested as text, and other binary files are refused
  instead of stored unsearchable. A file that cannot be read returns an error
  instead of raising.
- **Deleting from the knowledge base removes the data from disk.**
  `delete_document` left the document's stored file, and `clear` left every
  stored file plus the keyword index, which holds the text of every chunk;
  `clear` also kept that index in memory, so the next ingest wrote the cleared
  text back. An index file left by another BM25 backend is removed too.
  Deletion removes only a file directly inside the files directory, since a
  project can ship its knowledge base's `metadata.json`.
- **Switching models keeps the session's grants, sandbox and jobs.**
  `reinitialize` released every service and built new ones, so a model change
  in `/settings` asked again for everything allowed "for this session", shut
  down the sandbox kernels with their variables, and closed the job manager.
  None of these depends on the model. With `preserve_sessions=True`, which
  the CLI uses, they are carried over on both backends, also through a switch
  that fails, so restoring the previous model keeps them.
- **`kb_list` lists what was asked for.** It took the `limit` newest
  documents and only then applied `query`, so a match outside the newest 20
  was never listed; it returned up to `limit` documents from the project and
  again from the user knowledge base; and an unknown `source_type` was
  ignored. Filters now come first, the two knowledge bases are merged newest
  first and cut at `limit`, and an unknown `source_type` is an error.
  `KnowledgeBaseManager.list_documents(limit=None)` lists every document.
- **A document deleted while its summary was being built stays deleted.**
  `kb_read` and `backfill_sidecars` build a missing summary file by calling
  the LLM, then write it. A `delete_document` during that call was followed
  by the write, so the summary, derived from the document's text, came back
  and `kb_read` returned it. The write now happens only if the document still
  exists, under the lock deletion holds.
- **`update_memory` with only new tags keeps the memory findable.** Every
  update cleared the memory's embedding, but only a content change computed
  a new one, so after a tags-only update semantic search skipped the memory
  until the next restart. The embedding is now replaced only when the content
  changes.

## [0.6.1] - 2026-09-27

Security and stability fixes for 0.6.0. The permission engine now judges the
location a tool actually acts on, approving a search tool no longer approves
every URL, the OS sandbox protects credentials, the app's config and `.git`,
and `compile_document` can no longer read files outside the project or run
other programs. Tool errors, unanswerable permission prompts and HTTP error
pages no longer end a turn or pose as content, and the Python timeouts take
effect. Two interface changes, see *Changed*: `web_search` declares
`search.web`, and `compile_document` requires `output_pdf`.

### Security
- **The permission engine now judges the location a tool actually acts on.** `${workdir}`, `${home}` and `${app_name}` were expanded in tool arguments as well as in rules, so a crafted path could be judged inside the project while the tool acted outside it; and the engine expanded `~` and anchored relative paths to the project while the file tools did neither. Both sides now resolve arguments with one function, `agentic_cli.paths.resolve_path`: placeholders expand only in rule patterns, `~` expands in the tools too, relative paths resolve against the process's current directory, saved grants load literally, an argument of `*` is a literal name rather than the wildcard (so approving it can no longer grant every read), and an argument that cannot name a path is denied. `compile_document` also refuses an `output_pdf` that is a symlink and fixes its destination before compiling.
- **Approving a search tool no longer approves every URL.** `web_search` and the arXiv tools declared `http.read` with no target, so an approval was saved as `http.read *` and silently covered `web_fetch` and `kb_ingest_url` for any URL. The arXiv tools now declare their fixed arXiv endpoints with the new `Capability(..., target=...)`, and the PDF download refuses anything outside `https://arxiv.org/pdf/`. Filesystem, network and shell capabilities with no target warn at registration (an error in 0.7.0) and are approved one call at a time, and `http.read *`-style grants saved by 0.6.0 are dropped on load. A filesystem grant now covers the directory it names instead of that directory's parent, and never the filesystem root or a directory above home.
- **LangGraph no longer grants a tool's permissions by name.** Its permission wrapper looked tools up by name, so on the LangGraph backend a plain function sharing a registered tool's name inherited that tool's capabilities, or ran unchecked if the tool was `EXEMPT`. It now resolves tools by registry identity, as the ADK backend has since 0.6.0.
- **The OS sandbox around `execute_python` protects credentials, the app's config and `.git`.** Sandboxed code could read `~/.ssh`, `~/.aws` and other credential stores, the app's own `~/.{app_name}` (settings, permission grants, `.env`) and the project's `.env`; only `.git/hooks` and `.git/config` were write-protected, so the whole `.git` could be moved aside and replaced; and when the app was started from the home directory, all of home was writable. These locations are now denied whatever the configured policy says, the whole `.git` is write-protected, and a working directory that is home, an ancestor of home, or `/` is no longer made writable.
- **Sandbox sessions can no longer reach each other.** `sandbox_execute` session IDs were sanitized into directory and container names, so an empty ID named the directory holding every session (which the Docker backend mounts into the container) and IDs such as `a.b` and `a_b` shared one. IDs must now be 1–64 letters, digits, `-` or `_`, and anything else is refused. Docker container names also carry a per-process suffix, so two app processes using the same session ID no longer collide.
- **`compile_document` can no longer read files outside the project or run other programs.** TeX reads any file the user can read by default, so a document could `\input` an absolute path, a `..` path or a project dotfile such as `.env` (or dump any file with `\pdffiledump`), and the contents came back to the model in the log or the PDF — past the `filesystem.read` rules. And while `pdflatex` ran with `-no-shell-escape`, the `pdflatex` runs `latexmk` makes got TeX Live's restricted shell escape, which runs a list of programs. The TeX process now runs with shell escape off and paranoid file access (`shell_escape=f`, `openin_any=p`, `openout_any=p`), and the host's `TEXMFOUTPUT` is no longer passed through. Documents still find files by relative name in their own directory, `assets_dir` and the TeX installation. A new CI job verifies this against a real TeX Live.
- **`/settings` saves only what you changed, and never a credential.** It saved the whole live settings object, so a value that came from the environment for one run (`os_sandbox_enabled=false`, `raw_llm_logging=true`) or was derived at startup was written to the config and kept applying, and an application's own API-key fields were written in plaintext. It now saves exactly the fields the dialog changed (`save_settings(keys=...)`), nothing when nothing changed, and no field named like a credential or typed `SecretStr` is ever written.

### Changed
- **`web_search` declares its own capability, `search.web`.** Sending queries to the configured search provider is a different decision from fetching arbitrary URLs. Rules written for `http.read` no longer apply to `web_search`; add a `search.web` rule if you had one.
- **`compile_document` requires `output_pdf`.** Without it, the PDF was written next to the source with no `filesystem.write` check, so it could overwrite an existing PDF there that nothing had approved. The destination is now always given and always checked; an empty value is refused. The report-writer skill and the research demo already pass it.

### Deprecated
- **`agentic_cli.tools.google_search_tool` — deprecated, removed in 0.7.0.** It re-exported ADK's built-in `google_search`, which runs inside the model, so the permission engine never checks it. Use `agentic_cli.tools.web_search`. This reverses the 0.1.2 advice to use ADK's tool; the web search client removed then returned in 0.3.2. For native Google Search, import `GoogleSearchTool` from `google.adk.tools.google_search_tool`; in this framework it works only as an agent's sole tool, with `include_state_tools=False`. The name is no longer in `agentic_cli.tools.__all__`, importing the package loads no ADK code, every use warns, and a reference in agent configuration warns with a visible `FutureWarning`.

### Fixed
- **A tool result containing `[/…]` no longer fails the turn in the CLI.** Tool names and output were inserted into Rich markup unescaped, so an error such as `File not found: notes[/draft].md` raised a markup error after the tool had already run, and text like `[bold red]` restyled the output. They are now escaped and shown literally.
- **`update_memory` no longer breaks every Gemini request.** Its `tags` default was an internal `object()` marker, which ADK copied into the tool declaration, so any ADK agent on Gemini that included the tool failed before reaching the model. `tags` now defaults to `None`, which leaves tags unchanged, and an empty list clears them: models often send `null` for an argument they mean to omit, so `null` no longer wipes tags. A test now serializes every framework tool's declaration.
- **A permission prompt nobody can answer now denies the call instead of ending the turn.** With no input callback installed (a headless run, or a script driving the manager directly), a tool call with no matching rule raised out of the permission check and aborted the turn. The engine now denies the call with a reason the model can read, and a prompt that fails for any other reason is also a denial; cancelling the turn still cancels it. `ask_clarification` returns an error result in the same situation. `request_user_input` now raises `UserInputUnavailable`, a `RuntimeError` subclass exported from `agentic_cli.workflow`.
- **A tool that raises no longer ends the turn on the ADK backend.** ADK re-raises a tool's exception unless a plugin answers for it, so one bad call aborted the whole turn. The new `ToolErrorPlugin` turns the exception into `{"success": False, "error": ...}` so the model can recover; a call to a tool that does not exist gets the same treatment. LangGraph already did this. The framework tools that raised on ordinary bad input now return an error themselves: `write_file` when a parent path is a file, `edit_file` with an invalid regex replacement such as `\d`, `diff_compare` on a binary or unreadable file, and `job_list` with an unknown state.
- **`web_fetch` no longer treats an error page as the page.** A 404 or 500 response was returned as fetched content: `web_fetch` summarized it, `kb_ingest_url` stored it in the knowledge base, an arXiv PDF download accepted it, and it stayed cached for the cache lifetime. A 4xx or 5xx response is now a failure that names the status and is not cached. A `charset` the server declares that Python cannot decode with no longer raises: the body is decoded as UTF-8, and robots.txt rules still apply in that case instead of being ignored.
- **A `/settings` change that fails is undone instead of saved.** The dialog applied fields one at a time: when a later value was invalid, or the workflow could not restart with the new model or orchestrator, it reported the error but kept the earlier changes, and `/settings` saved them, so a model the app could not start with was applied again on the next run. After a failed model switch the session also stayed down on that model. `apply_settings` is now all or nothing: on failure every field is restored, the workflow is restarted on the model it was running, nothing is saved, and it returns `False` (`True` on success).
- **`python_executor_timeout` and `sandbox_timeout` now take effect.** `execute_python` and `sandbox_execute` had their own defaults in the tool signature (30 s and 120 s) and always passed them on, so the configured timeouts were never used. A call that gives no timeout now uses the setting, a timeout the call does give is used as given, and zero or a negative value is refused.
- **A timed-out `sandbox_execute` cell on the local backend is stopped, and the session keeps working.** The local Jupyter backend applied its timeout to the gap between two outputs, so a cell that printed steadily never timed out; and when a timeout did fire, the cell kept running, so every later call in that session queued behind it and timed out as well. The timeout now bounds the whole cell. When it expires, the cell is interrupted and the session's variables are kept; a cell that ignores the interrupt gets a new kernel, and the result says the session's variables were lost. The Docker backend already worked this way.
- **`write_file` and `edit_file` no longer change a file's permissions.** Atomic writes go through a temp file that is always created 0600 and then replaces the original, so editing a `0755` script made it non-executable and unreadable to anyone else, and every new file was 0600. An existing file now keeps its permission bits and a new file gets the process default (0666 minus the umask), as a plain write would; setuid/setgid are not carried over. The framework's own state files (settings, grants, memory, knowledge base) stay private.
- **`compile_document` allows 5 minutes by default instead of 2.** The timeout covers the whole build (several `pdflatex` passes plus `bibtex`/`biber`), which a long or figure-heavy document can take more than two minutes to finish. An explicit `timeout_s` is still used as given.

## [0.6.0] - 2026-08-04

Long-running jobs, durable sessions, a Docker sandbox backend, five P0 security
fixes, and a framework-wide correctness pass. **Breaking** — see *Changed* and
*Removed*; the tool-identity, session and turn-result contracts changed.

### Added
- **Durable sessions by default** (resumable conversations across restarts): conversation state is now persisted continuously by each orchestrator's **native** store, keyed by session id — ADK via `DatabaseSessionService` (SQLAlchemy async), LangGraph via a persistent checkpointer (`thread_id == session_id`). A single `session_store` setting (`sqlite` default, `postgres`, or `memory` for ephemeral) drives both backends; `BaseSettings.session_db_url()` resolves the shared async URL (`sqlite+aiosqlite:///{workspace}/sessions/sessions.db` by default). Persistence is **on by default** — each run gets a fresh durable session id, and **`--session <id>` resumes** a stored one (creating it if new). Durability is per-event/per-step (crash-safe mid-turn), full-fidelity (real events incl. function-call ids — which also makes long-running resume survivable across restarts), and needs no save-on-exit. `/sessions` lists/deletes from the native store (`list_sessions`/`delete_session` on the manager); new `BaseWorkflowManager.session_exists`/`recent_messages`. New deps `aiosqlite` + `greenlet` (SQLAlchemy async). Validated live end-to-end across a fresh manager over the same sqlite (`tests/integration/test_live_durable_sessions.py`). Built on ADK 1.33 — no ADK 2.0 upgrade needed (2.0's breaking Workflow-Runtime rewrite adds no session primitive `DatabaseSessionService` doesn't already provide).
- **Long-running job substrate** (`tools/jobs/`, Tier A milestone 1): typed long-running tools start detached work via an internal `JobManager` over pluggable execution backends behind one `JobBackend` interface (ships **subprocess** + **in-process**). The LLM only ever sees the tool — `JobManager` is internal infrastructure, never an LLM-facing tool, and there is no generic `job_submit`. Includes restart-safe completion (on-disk `exit_code` sentinel; subprocesses run detached with `start_new_session`), persistence under `~/.{app_name}/jobs/`, a concurrency cap + queue (`max_concurrent_jobs`, default 4), observe-only management tools (capability `jobs.manage`) — `job_status` is the recommended companion to a long-running tool (it returns state, a stdout tail, and the result once finished, so most agents need only it; `JOB_TOOLS == [job_status]`), with `job_result`/`job_logs`/`job_cancel`/`job_list` as opt-in extras (`JOB_MANAGEMENT_TOOLS`) that also power `/jobs` — the `@register_tool(long_running=True)` flag, and a `/jobs` command (`/jobs`, `/jobs all`, `/jobs <id>`, `/jobs cancel <id>`, `/jobs clean`). The framework ships only the generic substrate + observe-only tools: a typed long-running **starter** tool (the half that actually launches work and declares `long_running=True` + a `longrunning.<name>` capability) is application-provided, since it decides what runs and how. A subprocess-backed `run_shell_job` ships as a reference in `examples/jobs_demo.py` — it runs `sh -c` directly and does **not** go through the hardened shell tool (`tools/shell/`), so it is intentionally a demo, not a built-in. Auto-ingest-on-completion (push/resume) is deferred to a later milestone.
- **Harness Jobs UI monitor** (`cli/job_monitor.py`, Tier A milestone 2): a background `JobMonitor` task — started for the lifetime of the CLI session, independent of the agent loop — periodically reconciles the `JobManager` (so detached jobs advance state with no LLM turn) and renders a live jobs segment into the status bar (`jobs: 2 running, 1 queued`), with a transient `✓`/`✗`/`⊘` note when a job finishes. The status bar is the only background-safe UI surface (`thinking_prompt` boxes are turn-oriented and `add_*` prints directly, which would corrupt the live prompt; `set_status` only invalidates the app); `WorkflowController` stays the single composer of the bar and reads the segment the monitor publishes. New `examples/jobs_demo.py` exercises it interactively.
- **Long-running job push/resume auto-ingest — ADK** (Tier A phase 2): when a long-running job that opted in (`resume_on_complete`) finishes, the agent is automatically resumed with its result — no polling. On ADK the result is delivered to the pending call as a `FunctionResponse` (`GoogleADKWorkflowManager.resume_with_job_result`); long-running tools are wrapped as `LongRunningFunctionTool` so the model leaves the call pending. The harness coordinator (`BaseCLIApp.resume_finished_jobs`) drains finished jobs into **serialized resume turns at turn boundaries** — one turn at a time via a turn lock, never overlapping a user turn or the live prompt — rendered through the same UI path as a user turn (`MessageProcessor.process_resume`, sharing `_run_turn` with `process`). Gated by the opt-in `job_auto_resume` setting (default off); `/resume` triggers it on demand; the status bar shows `↻N to resume`. The resume association (`session_id`/`user_id`/`call_id`/`call_name`/`resume_state`) is tracked on the `JobRecord` and auto-filled from the active turn (`JobManager.submit(resume_on_complete=True)` reads the active session/user; `awaiting_resume`/`begin_resume`/`complete_resume` are the coordinator's query/claim/commit API). The coordinator and association layer are backend-agnostic; only `resume_with_job_result` is ADK-specific so far (LangGraph resume is not yet wired). A resume runs only when the originating conversation is still available (`BaseWorkflowManager.can_resume`, default False; ADK checks the session holds the pending call); when it isn't — e.g. the session was deleted, or the run used `session_store='memory'` and the CLI restarted (with the default durable store the session survives a restart) — the harness posts a "finished while its conversation was unavailable — fetch with `/jobs <id>`" notice instead of firing a dead resume turn (the persisted `↻N to resume` status-bar cue surfaces it across restarts; the result stays reachable by id). Validated live end-to-end (`tests/integration/test_live_job_resume.py`).

- **Release acceptance coverage for the shipped CLI.** The composed application is now exercised end to end: a headless suite drives the real `BaseCLIApp.process_input` and `MessageProcessor` against scripted `WorkflowEvent` streams, and a terminal smoke drives the actual console process through startup → `/help` → `/exit` over a pty, requiring no API key, network or LLM. A separate opt-in CI job builds the wheel, installs it into a throwaway virtualenv and runs the same session through the installed `research-demo` console script, checking that the packaged data files ship and that the expected version reaches the wheel name, the distribution metadata and `agentic_cli.__version__`.

### Changed
- **The persistent permission choice now describes its scope, not a file.** The prompt's third option reads `Allow always for this project` instead of `Allow always (save to project)`, which implied the grant is written into the repository. It never was: interactive grants persist to `~/.{app_name}/project_grants.json`, keyed by the resolved project path. Only the displayed label and the `ALLOW_ALWAYS_CHOICE` constant changed — authorization, grant scope, where grants are stored, rule matching and fail-closed behaviour are unchanged, and the former response wording is still accepted so an answer captured under it keeps meaning "always".
- **Background-job resume has an explicit delivery lifecycle.** `JobRecord.resumed` (a bool set *before* the turn ran) is replaced by `resume_state`: `pending → resuming → delivered | failed`, plus `resume_error` and `resume_owner`. The coordinator claims a job with `JobManager.begin_resume()` (only a terminal, `resume_on_complete`, pending record can be claimed) and closes it with `complete_resume(delivered=...)` — on success, failure, *and* cancellation, so no job is left `resuming`. A record found `resuming` at startup is recovered as `failed` (its result stays readable via `/jobs <id>`) rather than replayed, since the interrupted turn may already have run tools. `mark_resumed()` remains as a deprecated claim-and-complete shim; `JobRecord.resumed` is now a read-only property meaning "delivery reached a terminal state". Pre-existing records with the old boolean migrate on load. `ResumeState`/`ResumeStateError` are exported from `agentic_cli.tools.jobs`.
- **Rate-limited turns are no longer replayed by the CLI harness.** ADK appends the turn's input (the user message, or a resumed `FunctionResponse`) to the session while setting up the invocation — before the first event — so there is no point at which re-running the turn is side-effect free. `MessageProcessor` now invokes the event source exactly once and returns a failed `TurnResult` explaining that the turn was not retried; transient retries stay inside the provider client (ADK `HttpRetryOptions`, Anthropic `retry_max_attempts`). The "Retry in Ns?" dialog is gone.
- **Session APIs are user-scoped.** `session_exists`/`list_sessions`/`delete_session`/`recent_messages`/`load_session`/`save_session` take an optional `user_id` (defaulting to `settings.default_user` only when the caller omits it), and `on_session_end(session=SessionRef(...))` reads the conversation it is given. Identity is the `SessionRef(app_name, user_id, session_id)` triple, exported from `agentic_cli`. Backends without a durable store now leave `supports_sessions` False and the base hooks raise `NotImplementedError` instead of answering `False`/`[]`; `/sessions` says so explicitly.
- **Agent graphs are validated before anything is allocated.** Duplicate names, dangling `sub_agents` references, self-references, delegation cycles, a child with two parents, and **more than one root** now raise `AgentGraphError` (exported from `agentic_cli`) naming the offending agents — before model discovery, service creation, or the session service. Multiple roots were previously accepted and all but one tree was silently unreachable. Agents are built in dependency order, so declaration order no longer changes the hierarchy. Prompt factories are evaluated under the manager's settings and may take zero arguments or exactly one settings argument; other signatures, async factories, and non-string results are rejected by name.
- **Tools declare the services they need.** `@register_tool(..., requires="kb_manager")` replaces the central `BaseWorkflowManager._TOOL_SERVICE_MAP`, so a downstream tool can request any framework-provided service (`service_registry.KNOWN_SERVICE_KEYS`) without editing the framework; unknown or non-constructible keys raise at registration (`user_kb_manager` is not declarable — `kb_manager` creates both scopes). There is no mechanism for registering new service *types*.
- **Model discovery authority is tracked per provider.** A Google outage no longer makes the Claude listing non-authoritative, and an Anthropic outage no longer makes Anthropic's hardcoded fallbacks authoritative. `set_model()` and `validate_settings()` share one rule set (`BaseSettings.check_model()`), so the setter cannot accept a model startup would reject. An unknown model is never silently swapped for another; deprecated aliases still resolve, with a warning. A workflow manager's own model override joins the same all-or-nothing validation pass through the internal `_validate_settings_with_models()`; `validate_settings()` itself is unchanged and still returns `None`.
- **A tool name may only mean one thing, and sharing one is declared.** `ToolRegistry.register()` / `register_tool()` now raise `ValueError` for *any* already-registered name — matching capabilities are not grounds for silently aliasing callables with different docstrings or model-visible schemas. Two new opt-ins replace the guesswork: `declare_tool(name, ...)` declares a tool with **no backend-neutral implementation** (`ToolDefinition.func is None`, plus a new `variants` tuple), and `register_tool(..., variant_of=name)` registers a backend-native implementation of it, sharing the identity and permission contract while keeping its own signature. The ADK and LangGraph `save_plan`/`get_plan`/`save_tasks`/`get_tasks` are now declared once in `tools/_core/state_tools.py` and registered as variants: previously they contested the name and whichever module imported last silently won, so a bare `"save_plan"` in an `AgentConfig` resolved by import order and could hand an ADK agent a LangGraph tool. Such a bare name now raises "ambiguous" instead. `replace=True` still retires the old definition's identity bindings, and service substitution still requires the variant to be the *same* `ToolDefinition`.
- **An empty `ToolRegistry` is no longer silently replaced by the global one.** `ToolRegistry` defines `__len__`, so `registry or get_registry()` in `resolve_tool()` fell through whenever the caller's registry had no tools yet — resolving names it had never registered.
- **`declare_tool()` is exported from `agentic_cli.tools`** alongside `register_tool`, with `register_tool(..., variant_of=...)` for backend-native implementations. Minimal usage: declare the contract once (`declare_tool("save_plan", description=..., capabilities=EXEMPT)`), then register each backend's implementation against it. Variants are ordered by defining module rather than import order, ambiguity errors name them module-qualified, re-declaring with a different description raises, and a `replace=True` excludes the retired backend variants from `include_state_tools` injection so the model never sees a duplicate name. `ToolRegistry.canonical_for()` is new — assembly uses it to substitute a variant's canonical callable instead of a declaration's absent `func`.
- **Backends declare whether a *foreign* job can be cancelled** (`JobBackend.cancels_foreign_jobs`, default False; True for `SubprocessBackend`). Previously inferred from `survives_restart`, which answers a different question: a backend can publish a readable outcome without being remotely controllable.
- **The whole persisted job record is shared state.** Execution ownership stopped a second CLI from mangling a running job but also stopped it from ever learning the job had *finished* — the observer skipped the record, so a completed job stayed RUNNING in its view. Every mutator (`reconcile`, `cancel`, `clean`, both recovery paths) now reloads the durable record under the cross-process lock before acting, an observer picks up the outcome its owner persisted (or reads the sentinel itself when the backend is restart-safe), and **terminal transitions are monotonic**: a stale snapshot can no longer rewrite a recorded success as CANCELLED, and `clean()` cannot delete a job another manager is still running. A job whose backend cannot reach it from here (an in-process handle in another manager) is no longer *reported* cancelled — `cancel()` returns the record unchanged. Lock-unavailable behaviour stays fail-closed: `reconcile`/`clean`/`cancel` skip rather than write. A foreign job is now **polled** (backends publish their outcome durably, so an observer can read it) and only its `UNKNOWN` answer — "I hold no handle for this" — is ignored, so an observer sees a job finish even while its owner is alive but no longer polling. Terminal records are reloaded too, so `get()`/`list()`/`awaiting_resume()` reflect a delivery another manager completed, and `begin_resume()` judges terminality on the durable record rather than its own snapshot. Reading distinguishes **deleted** from **unreadable**: a record another manager cleaned away is forgotten rather than resurrected by a stale `get`/`cancel`/`begin_resume`/`complete_resume`, while an unparseable one is left untouched and fails closed. `clean()` will not delete a job whose delivery is in flight.
- **Job execution ownership is recorded.** `JobRecord.exec_owner` (`<host>:<pid>:<manager>`) is claimed under the cross-process lock *before* a backend is started, so two CLIs sharing the (user-scoped) jobs directory can no longer both launch the same QUEUED job, and a second CLI no longer polls a job whose in-process handle lives in another manager — which answered UNKNOWN and made a healthy job terminal and deliverable. A launch interrupted mid-claim is failed on the next start (`launch interrupted before the job started`), never replayed.
- **Tool identity is owned per `ToolRegistry`.** `bind_tool_identity()`/`identify_tool()` are unchanged as module-level helpers for the framework's default registry, and `ToolRegistry.bind_identity()`/`identify()` are new. A tool registered into an application's own `ToolRegistry` is no longer visible to the framework's identity checks: it passes through tool assembly untouched and is denied by the permission engine. Keeping the map on the instance is also what lets a short-lived registry (with its definitions and their closures) be garbage collected — the previous module-level map held every definition strongly, forever.

### Removed
- **Legacy JSON session snapshots removed** (`persistence/SessionPersistence`/`SessionSnapshot`, the `_extract_session_data`/`_inject_session_messages` hooks, and the on-exit-save / on-startup-inject path). It saved only on a clean exit (a crash lost the session) and rebuilt tool calls/responses **without their ids** (and dropped thinking), losing fidelity on resume. Superseded by the native durable stores above, which persist continuously with full fidelity. There is no migration of old JSON sessions.
- **`skill_scripts_enabled` setting removed.** Turning it on exposed ADK's `run_skill_script` while the supported manager path supplies no code executor, so every call answered `NO_CODE_EXECUTOR`. Script execution is now enabled by passing a `code_executor` to `make_skill_toolset()` — the thing that actually makes it work — and `make_skill_toolset(scripts_enabled=...)` is gone. Skill discovery/read tools and the L1 metadata injection are unaffected.

### Fixed
- **ADK multi-agent delegation works again.** Two defects made the built-in agent hand-off unusable, so any app declaring `sub_agents` could not delegate at all. (1) `PermissionPlugin` unwraps `.func` only for *exact* ADK function-tool types, and ADK's auto-injected `TransferToAgentTool` is a `FunctionTool` **subclass** — so the routing tool resolved to no registry identity and was denied as unregistered, even with permissions disabled. Its exact class is now trusted on the same terms as the others (ADK builds it as `FunctionTool(func=transfer_to_agent)` and overrides only `_get_declaration()`, never `run_async`); every other subclass, forged object and same-named tool stays denied, and no name-based authority is restored — the gate remains fail-closed. (2) ADK builds the tool's *model-visible* description from `transfer_to_agent`'s docstring, which through 1.37.0 advises callers to "use TransferToAgentTool instead of this function directly" — guidance meant for Python callers that led models to emit the class name, which ADK rejects. A narrowly scoped before-model plugin corrects that description on the prepared request: only for the exact native tool, only while the misleading text is present, writing `description` alone (name, schema, required fields and the agent-name enum are preserved, and the upstream `__doc__` is never mutated). It is idempotent and becomes a no-op on any ADK release that ships a corrected docstring (fixed upstream in 2.x).
- **`/memory` and `/kb-backfill` no longer error while the workflow is starting.** `app.workflow` raises until the controller reports READY, so both research-demo commands surfaced the generic "Error executing command: Workflow not initialized yet" during background initialization. They now show a warning that initialization is still in progress, matching the built-in commands' behaviour.
- **ADK permission gating no longer trusts a tool's name (P0).** `PermissionPlugin` resolved capabilities via `get_registry().get(tool.name)`, and ADK derives that name from the callable — so an unregistered function named `ask_clarification` inherited the genuine tool's EXEMPT status and ran ungated. Capabilities are now resolved through a registry-owned identity binding, and **only** that: the map is keyed by `id()` and every hit is confirmed with `is` against a weak reference, so a forged `__eq__`/`__hash__` cannot impersonate a registered callable; there is no name fallback, so a custom `BaseTool` named after an EXEMPT tool is denied; `.func` is unwrapped only for the exact ADK types whose contract is to call it (`FunctionTool`, `LongRunningFunctionTool`), so a wrapper merely *exposing* a genuine callable is denied; and MCP detection is `isinstance(tool, McpTool)` rather than a class-name match. Native ADK tool objects the framework builds (skill tools) are bound explicitly at construction. Renamed tools, long-running wrappers, service-bound factory variants, skill tools, and real MCP tools are unaffected.
- **Tool assembly uses registered identity, not `__name__`.** `register(func, name=..., requires=..., long_running=True)` leaves the caller holding a callable whose `__name__` is the private implementation name; an `AgentConfig` listing it never got its declared services created, never got the `LongRunningFunctionTool` wrapper, never picked up its service-bound variant, and exposed the private name to the model. All four now resolve through the registry, and **only** by identity: an application's own callable that happens to share a registered tool's name is no longer given that tool's services, substituted for its service-bound variant, or wrapped as long-running — it stays itself, and is denied at permission time. String tool references and renamed registered callables are unaffected.
- **Job resume metadata is atomic across processes.** Only the claim transitions took the cross-process lock; every *other* metadata write (a poll that found the job finished, a cancel, a launch) rewrote the whole record from memory, including stale resume fields — so a second CLI merely observing a job erased the first one's claim and could then deliver the same result. A plain write now re-reads and preserves the on-disk resume fields under the same lock, startup recovery re-reads inside the lock before deciding (it was acting on a pre-lock snapshot and could rewrite a completed delivery as failed), and a lock that cannot be taken fails the claim and skips recovery instead of proceeding unsynchronised. **Without the lock nothing shared is written at all**: an unlocked read-then-rewrite is the very race the lock prevents, so a persist that cannot lock is skipped (only the *creation* of a record that does not exist yet is safe), and `complete_resume()` leaves the durable record `RESUMING` — recovered as failed later, never re-delivered — rather than risk regressing a `DELIVERED` another process just wrote.
- **Every runtime-effective model is validated and normalized.** A manager's own model — `Manager(model=...)`, `reinitialize(model=...)`, or one cached from a `settings.get_model()` that ran before discovery — bypassed validation entirely: an unusable id reached the provider, and a deprecated one was never replaced. It now joins `default_model` and the per-agent overrides in one pass, and rewrites are applied only after *all* of them validate (they used to be written as each model was checked, leaving the configuration half-rewritten by a call that raised).
- **A failed service constructor releases its predecessors.** `_build_services()` builds into a local dict; when a later constructor raised, that dict was dropped with an already-built SandboxManager or JobManager inside it — never published, so nothing could ever close its pool.
- **Shutdown survives a cancelled caller.** `WorkflowController.close()` did its teardown inline, so cancelling whoever asked for it (Ctrl+C during exit, a cancelled task group) abandoned a manager half-cleaned or a construction still running in the executor — and a later `close()` returned immediately because `_closed` was already set, reporting a shutdown that never happened. The teardown now runs in a single-flight task the controller owns; callers join it under a shield, so a cancelled caller cannot stop it and a later `close()` waits for it. `cancel_init()` is public and may be awaited directly: cancelling it mid-settle used to consume the construction claim and strand the manager (the claim is single-shot, so even the fallback callback could not take over); the claim is now handed back and the callback re-armed.
- **A manager built in the init executor is never orphaned.** The `run_in_executor` future was awaited unshielded, so cancelling initialization cancelled the asyncio future while the (uncancellable) worker thread carried on — and asyncio then discarded the manager it returned. The await is now shielded and the construction tracked: shutdown waits for it and releases it, with a done-callback as the fallback, so it is cleaned exactly once and never published.
- **A recovered controller no longer reports the old failure.** `WorkflowController._init_error` was cleared only at the start of a background init, so after a failed reinitialization that then succeeded the controller was `READY` while `ensure_initialized()` returned False and the status bar read "Init failed - check API keys". Every successful init/reinitialize/swap now clears it, and readiness is derived from the state rather than from the presence of a past error.
- **Cancelling during a HITL prompt no longer strands a thinking box.** The dialog's `finally` unconditionally opened a replacement events box, including while the turn was unwinding, leaving a panel nothing would finish; the box is now reopened only when the prompt actually returns, and every path finishes it exactly once.
- **Background-job resume claims are safe across processes.** `begin_resume()`/`complete_resume()` consulted only in-memory records, so two CLIs sharing the (user-scoped) jobs directory both saw `pending` and delivered the same result into two conversations. The transition now happens under an inter-process file lock, re-reading the record from disk. A claim records its owner (`<host>:<pid>`), and startup recovery fails only claims whose owner is *gone* — another live process mid-delivery is left alone instead of having its claim yanked. Only the claiming process may `complete_resume()`.
- **Deprecated model aliases are actually replaced at runtime.** `check_model()` returned the live replacement but only `set_model()` wrote it back, so a `default_model` loaded from `settings.json`/the environment — and every `AgentConfig.model` override — kept the dead id and sent it to the provider. `validate_settings()` now rewrites both in place.
- **The turn boundary is safe end to end.** Cancelling the caller of `MessageProcessor` left the child consumer task driving the workflow while the turn's callback and state were torn down; it is now cancelled and awaited first. The HITL input callback is **context-local** (`set_input_callback()` stores into a per-manager `ContextVar` and returns a token), so a second consumer cannot capture a running turn's prompt and one consumer's `clear_input_callback()` cannot unregister another's. `EventType.ERROR` is now handled: rendered as it arrives, and a non-recoverable one makes the turn `FAILED`/`delivered=False` (previously it was silently dropped and the turn reported `COMPLETED`, so a failed job resume was recorded as delivered). `recoverable=True` is surfaced as a warning and leaves the outcome to the stream.
- **Lifecycle races closed.** A turn admitted after a queued cleanup ran against released resources (a `None` runner); admission now re-checks readiness while holding the turn lock and reinitializes once, or fails cleanly. Service construction runs on a worker thread that cancellation cannot stop, and used to publish into the manager after a rollback; it now builds into a local dict, publishes only while the attempt still owns initialization, and releases anything the thread finished building after a cancellation. `WorkflowController` serializes init/reinitialize/swap/close, so concurrent swaps cannot leak a manager and nothing can publish after `close()`; `controller.workflow` refuses to hand out a manager that is not `READY`.
- **A failed reinitialization no longer discards the conversation.** The controller cleaned up the manager whose own `reinitialize(preserve_sessions=True)` had just restored its session service — closing it, which with `session_store='memory'` took the whole conversation with it. The manager is now retained (state `FAILED`, not handed out) and the next initialization revives it; only if reviving fails is it released and replaced.
- **The documented minimal `AgentConfig` could not construct an ADK agent.** `description` defaulted to `""` but was converted to `None`, which ADK (typed `str`) rejects — so the README quick-start raised `ValidationError`.
- **Workflow lifecycle is transactional.** `initialize_services()` rolls back what a failed attempt allocated; `reinitialize(preserve_sessions=True)` reuses the live session service instead of building a replacement it then discarded unclosed, and preserves it across a failure; a failed in-place reinitialization leaves the controller `FAILED` rather than READY over an uninitialized manager (`WorkflowController.state`, exported as `WorkflowState`). `cleanup()` is idempotent, awaits async `close()` on owned resources, and isolates each closer so one failure cannot skip the rest. `ensure_initialized()` retries a failed attempt.
- **A manager serializes its turns.** `process()`/`resume_with_job_result()` hold a turn lock (released on cancellation), and lifecycle mutation takes it too, so overlapping consumers cannot drain each other's plugin event buffers and cleanup cannot tear the backend down mid-stream. Per-turn session/user identity remains a `ContextVar`, correct under nesting and in spawned tasks.
- **Credentials accept constructor arguments.** `BaseSettings(google_api_key=...)` bound nothing (the field had only an env alias, and `extra="ignore"` swallowed the kwarg); the fields now accept both forms, stay out of `repr()`, and a misspelled credential kwarg raises instead of vanishing.
- **Model validation runs after discovery and covers per-agent overrides**, so a model that exists but predates the static fallback list is no longer rejected at startup, and an `AgentConfig.model` pointing at a provider with no credential fails at startup instead of mid-run. Provider listings run off the event loop and their clients are closed.

### Security
- **`web_fetch` no longer reaches internal networks (P0-5).** A new `PinnedTransport` resolves every A/AAAA record up front, rejects the request if *any* address is non-global (including NAT64 and 6to4-relay forms), then connects to the validated IP with `sni_hostname` set so TLS still binds to the hostname — closing the DNS-rebinding window between check and connect. Redirects and `robots.txt` go through the same transport, and response bodies are capped while streaming.
- **Sandbox file transfer is symlink-safe (P0-2).** Input staging and output collection use `copy_regular_file_no_follow()` and refuse to follow symlinks; the outputs directory is created `0700`. A planted symlink in the inputs or outputs directory could previously redirect a read or a write outside the sandbox. Note that `O_NOFOLLOW` guards only the final path component, so the parent directory is `lstat`ed as well.
- **`compile_document` host execution is contained (P0-3).** LaTeX builds run in a private temp directory with an exact `TEXMF` env allowlist, an anchored source filename, `RLIMIT_FSIZE`/`RLIMIT_CPU` caps on the child, bounded captured output, and a tail-read of the compiler log. Timeouts are enforced with SIGKILL.
- **`glob`/`grep` are contained to the authorized root (P0-4).** Patterns can no longer escape it, scan and result ceilings are applied before the walk rather than after, directories no longer consume the file budget, and truncation is reported instead of silently returning a partial answer. The ripgrep path bounds its output to a temp file with a capped read.
- **The permission engine fails closed (P1-7).** A missing engine denied nothing; it now denies.
- **Project config can no longer flip security boundaries (P0-1).** A cloned/untrusted repo's `./.{app}/settings.json` (and a cwd-relative `.env`) is now restricted to an explicit deny-by-default allowlist of benign keys (`_PROJECT_SETTABLE_KEYS`) — model/behavior, retry & request timeouts, sandbox *resource* limits, non-exec tool config, `session_store`, and display/logging verbosity. Security-sensitive fields set by a project file — `stateful_executor_backend`, `sandbox_image`/`sandbox_container_user`/`sandbox_data_mounts`/`sandbox_outputs_dir`, the `os_sandbox_*` policy, `skills_dirs`, `shell_sandbox_type`/`shell_docker_image`, `raw_llm_logging`, `workspace_dir`, permission rules, and secrets — are dropped with a logged warning rather than rejected (the filter drops non-allowlisted keys instead of raising). Real environment variables and the user `~/.{app}/settings.json` remain fully trusted. Previously only `permissions_enabled` was stripped, so a repo could select the host executor, bind mounts, and container image. **Consequence:** put secrets/keys in real environment variables or a user-level file, not in a cwd `.env`.
- **Interactive "Allow always" grants moved out of the repo (P0-1).** Persistent permission grants now live in `~/.{app}/project_grants.json`, keyed by the resolved project path, instead of `./.{app}/permissions.local.json` (which a repo could force-track and ship as trusted allow-rules). A clone at a different path carries no grants (re-grant on first use); a repo-shipped `permissions.local.json` is no longer loaded. **No migration** — existing local grant files are ignored; re-grant when prompted.

## [0.5.3] - 2026-06-14

### Added
- **Session fact extraction now runs on exit** (`auto_extract_session_facts`): `BaseWorkflowManager.on_session_end()` is invoked from the CLI shutdown path (`BaseCLIApp._extract_session_facts_on_exit`), extracting key facts/preferences from the conversation into memory. Previously the hook had no call site. `on_session_end()` now also sources the session messages itself (from the live backend session) when called with no arguments; it remains a safe no-op without a memory store, and never blocks shutdown.

### Removed
- **Tool Reflection Store removed** (`save_reflection` tool, `ReflectionStore`, `REFLECTION_STORE`, and the `enable_tool_reflections` setting). Introduced in v0.5.0 as a "cross-session learning primitive," it shipped only as a standalone store + tool — the planned injection and session-end wiring were never completed, so it was inert from v0.5.0 through v0.5.2 (the v0.5.0 changelog's "wired via session-end hook" was inaccurate). The design also conflated mechanical failure-capture with LLM heuristic synthesis in a single opportunistic tool the model had to remember to call. Removed rather than finished; tool-failure heuristics, if wanted later, are better served by automatic capture + session-end synthesis (mirroring `auto_extract_session_facts`) or by tagged entries in the existing memory store.

### Security
- **`grep` ripgrep argument injection fixed** (`tools/grep_tool.py`): the LLM-supplied `pattern` was passed to ripgrep as a bare positional, so a value like `--pre=<cmd>` was parsed as a flag and could run an arbitrary program per searched file — remote code execution holding only `filesystem.read`. The pattern is now passed via `-e` and option parsing is terminated with `--` before the path, so neither can be interpreted as a flag.
- **`execute_python` library escape closed** (`tools/executor.py`): the AST/name allow-list cannot neutralize `numpy`/`pandas`/`scipy`/`sklearn`/`matplotlib`, which re-expose file, network, and pickle I/O through public APIs (e.g. `numpy.DataSource().open()`, `pandas.read_pickle(url)`) — an escape from the in-process restrictions (arbitrary file read, pickle-based code execution) when no OS sandbox is active. These `SANDBOXED_MODULES` are now importable **only when `os_sandbox_enabled=True`**; without it, only the pure-computation `CORE_MODULES` are available. The class docstring now states that the AST validation is defense-in-depth, not a security boundary.
- **arXiv PDF download SSRF fixed** (`tools/arxiv_source.py`): `download_pdf` issued a raw `httpx.get(follow_redirects=True)` with no URL validation or size cap on a `pdf_url` taken from a remote Atom feed — bypassing the hardened `ContentFetcher`. It now routes through `get_or_create_fetcher().fetch()`, inheriting SSRF validation (private-IP/redirect blocking), DNS-rebinding checks, and the byte cap. The arXiv API endpoints were also switched from plaintext HTTP to HTTPS to remove the on-path feed-rewrite vector.

### Changed
- **`execute_python` no longer exposes `numpy`/`pandas` (etc.) by default.** Enabling them requires `os_sandbox_enabled=True` (with `sandbox-exec` on macOS or `bwrap` on Linux). This is a deliberate, user-visible reduction of the default capability surface.

### Fixed
- **ADK session resume was a silent no-op** (`workflow/adk/manager.py`): `_inject_session_messages` appended events to the copy returned by `create_session`, so the stored session stayed empty and "Session resumed" restored nothing on the ADK backend. Now uses `append_event` with real `google.adk.events.Event` objects so events land in the stored session.
- **Corrupt sessions index no longer hides every session** (`persistence/session.py`): a corrupt or non-dict `_sessions_index.json` read as empty, so the next save reset it to a single entry and all other sessions vanished from `list_sessions()`. The index now rebuilds from the session files on any parse/shape error (and a non-dict payload no longer raises `AttributeError`).
- **`MemoryStore` is now thread-safe** (`tools/memory_tools.py`): added a lock around `store`/`update`/`delete`/`search` and the full-file `_save` (note `search` is a writer — it bumps access counters). Prevents "dictionary changed size during iteration" and lost writes when LangGraph's `ToolNode` runs tools concurrently in executor threads.
- **Atomic writes are now durable** (`file_utils.py::_atomic_write`): fsync before the rename (so a crash can't persist the rename ahead of the data and destroy the previously-good file), a unique temp filename (two concurrent writers no longer truncate a shared `.tmp`), and explicit UTF-8 (no locale-dependent `UnicodeEncodeError`). Applies to all persistence consumers (settings, sessions, memory).
- **LangGraph graph construction was completely broken** (`workflow/langgraph/graph_builder.py`): `build()` called the local `_get_tools(config)` helper in the agent-node loop before it was defined further down the function, so Python treated `_get_tools` as an unbound local and every graph build raised `UnboundLocalError`. The helper (and `_overrides`) are now defined before first use. This went unnoticed because the dev env had no `langgraph` installed, so the build tests were skipped.
- **LangGraph sqlite/postgres checkpointers were nonfunctional** (`workflow/langgraph/persistence/checkpointers.py`): `create_checkpointer` returned `SqliteSaver/PostgresSaver.from_conn_string(...)` directly, but in current `langgraph-checkpoint-*` that is a context manager (not a saver), and the sync savers can't serve the async `astream_events` path. `create_checkpointer` is now async and uses the async savers (`AsyncSqliteSaver`/`AsyncPostgresSaver`): it enters the connection context, calls `setup()`, and returns `(saver, context_manager)`; `LangGraphWorkflowManager` closes the context manager in `cleanup()`. The `langgraph` extra now also pulls `langgraph-checkpoint-sqlite`/`-postgres`.
- **LangGraph node `retry` deprecation** (`workflow/langgraph/graph_builder.py`): `graph.add_node(..., retry=...)` updated to `retry_policy=...` (`retry` is deprecated since LangGraph 0.5, removed in 2.0).
- Test suite is collectable in the default dev env again: `pytest.importorskip` guards added to `test_context_window.py`, `test_langgraph_state_tools.py`, and `test_backend_isolation.py`, which imported `langgraph`/`langchain_core`/`google.genai` unconditionally. The hybrid-search test now guards on `bm25s`, and `conftest.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` so the real-FAISS and torch-backed tests (the `kb` extra) don't abort the interpreter on the duplicate OpenMP runtime.
- **FAISS index could be left corrupt by a crash** (`knowledge_base/vector_store.py`): `save()` wrote the index in place via `faiss.write_index(self._index, path)`, so a crash mid-write left a truncated `index.faiss` — and `faiss.read_index` raises on a torn file, bricking the whole knowledge base until it was deleted by hand. The index is now written to a temp file in the same directory and `os.replace`d into position (atomic), with the temp cleaned up on failure; the misleading "mappings first is crash-safe" comment was corrected to describe what is actually guaranteed.
- **Settings UI could persist invalid values** (`config.py::update_setting`): the non-special path used `object.__setattr__`, bypassing Pydantic entirely, so a wrong-typed or out-of-range value from the settings dialog was written straight to the instance and saved to `settings.json`, poisoning later runs. It now goes through `__pydantic_validator__.validate_assignment`, which type- and constraint-checks the value (and rejects unknown keys) before it lands — raising `ValidationError` (a `ValueError`, already handled by `apply_settings`).
- **Ctrl+C now actually cancels an in-flight workflow** (`cli/message_processor.py`): the status bar advertised "Ctrl+C: cancel", but the binding only finished the thinking boxes — the workflow kept streaming and burning tokens. The event stream is now consumed in a cancellable task that a watcher aborts when the boxes are finished out from under it (the HITL dialog window is exempted), so Ctrl+C stops the run and prints "Cancelled."
- **Quickstart tools were silently denied** (`README.md`): the README's `greet` example passed an unregistered raw callable and called registration "optional", but the permission engine (on by default) fails closed and denies any tool without a capability declaration on both backends. The quickstart now registers `greet` (`capabilities=EXEMPT`) and the docs state that registration is required for a tool to run.
- **Gemini 2.5 thinking config caused HTTP 400 on every call** (`workflow/adk/manager.py`): `_get_planner` always built `ThinkingConfig(thinking_level=...)`, but `thinking_level` is a Gemini-3-only field — Gemini 2.5 models (including the default `gemini-2.5-flash`) reject it with `400 "Thinking level is not supported for this model"`. With the default `thinking_effort=medium`, every Gemini call failed (the ADK demo was unusable out of the box). The manager now uses the numeric `thinking_budget` for Gemini 2.5 models and reserves `thinking_level` for Gemini 3. Surfaced by the new live scenario tests.

## [0.5.2] - 2026-05-01

### Security
- **`kb_ingest` split into `kb_ingest_text` / `kb_ingest_file` / `kb_ingest_url`**: the previous unified tool declared only `kb.write` (auto-allowed by the builtin `kb.*` rule) while internally reading arbitrary local paths and fetching arbitrary URLs. The split lets the permission engine gate `filesystem.read` and `http.read` at the right entry point, and the URL path now flows through the hardened `ContentFetcher` (URLValidator + manual redirect revalidation + DNS-rebinding mitigation).
- **Concept-page slug traversal blocked** (`ConceptStore`): explicit slugs are validated against a strict `[a-z0-9-]+` allowlist, and `_concept_path` asserts the resolved path stays under `base_dir`. A slug like `../../etc/passwd` is now rejected before any filesystem write.
- **Webfetch redirect handling rewritten**: `ContentFetcher.fetch` no longer follows redirects via httpx. Each `Location` is revalidated through `URLValidator` *before* the next GET, cross-host redirects are reported without contacting the new origin, same-host redirects re-check `robots.txt`, and the redirect chain is capped at 5.
- **`os_sandbox_enabled=True` now fails closed**: when shell or Python execution is requested with sandboxing on, both executors refuse to run if the resolved sandbox is `NoOpSandbox` or wrap fails — instead of silently dropping back to plain subprocess/ulimit.

### Changed
- **`kb_ingest` tool removed** in favor of the three split entry points; `KB_WRITER_TOOLS` and `make_kb_tools` updated. Internal helper renamed: `_ingest_document_with_kb` → `_ingest_text_with_kb` / `_ingest_file_with_kb` / `_ingest_url_with_kb`.
- **research_demo agent guide** updated to direct ingestion at `ingest_arxiv_paper` for arXiv papers and at the typed `kb_ingest_*` tools for everything else.

## [0.5.1] - 2026-04-18

### Added
- **Capability-based permission engine** (PR #72): Framework-independent engine that replaces the ConfirmationPlugin-based HITL. Tools declare capabilities (e.g. `filesystem.write(path=...)`, `http.read`, `shell.exec`) via `@register_tool(capabilities=...)`. Rules are evaluated from four sources — builtin defaults, user `~/.{app_name}/settings.json`, project `./.{app_name}/settings.json`, and in-memory session. When no rule matches, the user is prompted with `Allow once / for session / always (save to project) / Deny`; "always" grants persist into project settings.
- **Matchers**: `PathMatcher` (with `**` glob), `URLMatcher`, `ShellMatcher`, and `StringGlobMatcher`.
- **ADK `PermissionPlugin`**: capability gating for ADK agents.
- **LangGraph `wrap_tool_for_permission`**: per-tool permission wrapping for LangGraph `ToolNode`.
- **`permissions` and `permissions_enabled` settings** for runtime control.
- **`EXEMPT` sentinel**: opts a tool out of the permission engine (used for backend state tools and ADK `transfer_to_agent`).
- **Real BM25 backends**: `bm25s` (preferred) and `rank_bm25` fallback.

### Changed
- **`@register_tool`** now requires the `capabilities=` kwarg.
- **Default grants broadened**: `filesystem.*` auto-extends to the parent directory; `memory.*` and `kb.*` are allowed by default.
- **Ask prompt** now shows the directory-scope target.
- **Workflow init**: `_ensure_managers_initialized` runs in a worker thread to avoid blocking the event loop.
- **HITL confirmation** extracted into a backend-neutral module during the permissions migration.
- **Memory tools**: deduped registry-bound and factory-bound entry points.

### Fixed
- Matcher canonicalize/matches preserves the `*` wildcard.
- `KnowledgeBaseManager` concurrency contract tightened.

### Removed
- **`PermissionLevel`** (SAFE / CAUTION / DANGEROUS), `ConfirmationPlugin`, `_wrap_for_confirmation`, `hitl_tools`, and the `hitl_enabled` setting — superseded by the permission engine.

## [0.5.0] - 2026-04-17

### Added
- **Knowledge Base concept pages** (PR #70): Agent-authored concept/summary pages via `kb_write_concept` and `kb_search_concepts`. Title-weighted case-insensitive search, slug-based addressing, merge-on-overwrite, UTC timestamps.
- **Hybrid BM25 + vector KB search** (PR #69): `kb_search` fuses BM25 and vector results with Reciprocal Rank Fusion. New `create_bm25_index` abstraction, structure-aware document chunking.
- **Per-document KB sidecars**: Markdown sidecars written at ingest, surfaced via async `kb_read`. Lazy-regenerated on first read if missing. Append-only `ingest_log.md` audit trail and auto-maintained `index.md`. New `backfill_sidecars()` with per-document locking and in-progress guard.
- **KB tool bundles**: `KB_READER_TOOLS` and `KB_WRITER_TOOLS` for convenient agent wiring.
- **MemoryStore lifecycle** (PR #66): Embedding-backed semantic search, contradiction detection (`store_with_similarity_check`), `ForgettingPolicy` + `apply_forgetting()`, archive filtering, `update_memory` and `delete_memory` tools.
- **Tool Reflection Store**: Bounded per-tool heuristic memory (`save_reflection`) learned from failures, wired via session-end hook.
- **OS-native sandboxing** (PR #63): macOS seatbelt and Linux namespace sandboxes for shell and Python execution.
- **Dual thinking boxes** (PR #62): Persistent task-progress box alongside the ephemeral LLM-events box; task state persists across turns. New status icons (`[✓]`, `[▸]`).
- **ADK `ConfirmationPlugin` + LangGraph tool wrapper**: Framework-level HITL for `DANGEROUS` tools.
- **ADK `LLMLoggingPlugin`** replaces `LLMEventLogger` for structured LLM traffic logging. **`TaskProgressPlugin`** emits task progress events.
- **Dual-backend state tools**: Native planning/task tools for ADK (`tools/adk/state_tools.py`) and LangGraph (`tools/langgraph/state_tools.py`) built on shared `tools/_core/` logic.
- **`research_demo` is now a pip-installable console script**; new `/kb-backfill` demo command.

### Changed
- **KB tool naming**: `search_knowledge_base` → `kb_search`, `ingest_to_knowledge_base` → `kb_ingest`. Added `kb_read`, `kb_list`.
- **Service registry** (PR #65): Replaced 8 per-concern ContextVars with a unified service registry; tools reach KB, memory, sandbox, reflection stores, etc. through it. Self-contained, backend-specific tool factories.
- **ArXiv flow** (PR #67, #68): `ArxivSearchSource` is service-registered, async-safe, and handles PDF download + ID parsing. ArXiv ingestion moved to `arxiv_tools.ingest_arxiv_paper`. Search results expose `pdf_url`/`abs_url`/`src_url`. Id-indexed entry cache.
- **Workflow manager simplification** (PR #64): Private internals, removed public `graph` property, inlined native `part.thought` check, simplified initialization.
- **KB ingestion** uses async LLM summarizer; densified sidecar prompt with higher output budget; `embedding_device` autodetection.
- **`persistence/_utils.py` → `file_utils.py`** at the package top level.
- **Cross-KB search** uses RRF fusion; `PlanStore` decoupled from task progress display.

### Removed
- **`@requires` decorator** — replaced by service-registry detection.
- **`open_document` tool** (CLI-app concern, not framework) and **`unified_search` tool** (buggy, redundant).
- **`ArtifactManager`** and activity-logging dead code.
- **`context.py`**, **`task_progress.py` module**, legacy `planning_tools.py` and `task_tools.py` — state tools auto-inject per backend.
- **`ThinkingDetector`** (inlined into native `part.thought` check).
- **Old HITL infrastructure** — superseded by `ConfirmationPlugin` and the LangGraph tool wrapper.

### Fixed
- Concept timestamps use UTC with trailing `Z`; `kb_search` rejects whitespace-only queries.
- `kb_read` PDF lazy-gen fallback; drops frontmatter; adds scope.
- `KnowledgeBase.clear()` removes sidecars and rebuilds index; `delete` drops lock entry.
- KB audit log uses UTF-8 + UTC timestamps.
- Tags sentinel handling, `load_all` filter, re-embedding on update, contradiction-detection edge cases in `MemoryStore`.
- Eager detection for missing ML deps; `Content-Type` PDF detection in `web_fetch`.
- Final task-progress emission at end of event stream; full-color styling for the task box.
- Research demo: stale prompts, bundle/tool-name alignment, path-placeholder escaping, service-registry push in `/kb-backfill`.

## [0.4.4] - 2026-03-11

### Added
- **Session Save/Resume**: Persistent conversations across CLI exits with `/save` and `/resume`
- **Sandbox Executor**: Stateful multi-turn Python code execution with sandboxing and default deps
- **Context Window Management**: Native ADK and LangGraph context trimming with source-level detection
- **Context Window Visibility**: Trim detection, status bar token display, and `/status` breakdown
- **Dynamic Model Registry**: Replace static model lists with live API discovery from Google/Anthropic
- **Task Progress Display**: Rich-colored task progress in thinking box, persisted across turns

### Changed
- **Architecture**: Separated workflow+tools layer from UI/CLI layer; composable settings mixins
- **DRY/SOLID Cleanup** (PR #59, #60): Deduplicated config paths, ArXiv parsing, session persistence, artifact loading; extracted `drain_trim_events()`, `format_detail_rows()`, `format_task_checklist()`; removed dead code (`get_help()`, `FinanceResearchState`, unused settings introspection); replaced dynamic `type()` with `_SessionEvent` class; moved token-drop heuristic into `UsageTracker`
- **MessageProcessor**: Removed dead code, unused params, cleaner state init
- **HITL**: Removed dead Future-based machinery, simplified callback path
- **Ripgrep**: Cache availability check with `lru_cache`

### Fixed
- Executor import validation blocking allowed submodules
- Settings not persisting (replaced `exclude_defaults` with explicit exclusion)
- `verbose_thinking` not persisting across restarts
- Thread safety, path traversal, and TOCTOU race conditions in persistence
- VectorStore crash safety: write mappings before FAISS index
- Embeddings: update in-memory state after `ingest_document`
- `open_document`: extension allowlist, DANGEROUS permission, audit logging

### Removed
- `FinanceResearchState` (domain-specific code in shared library)
- Dead `get_help()`, `get_ui_section`, `is_ui_hidden` methods
- Dead `generate_tool_summary`, `clear_context`/`unbind_context`, model constant re-exports
- Dead `cli/settings.py` re-export shim

## [0.4.3] - 2026-02-12

### Changed
- **Overengineering Cleanup**: Removed ~550 lines of dead code — StateSnapshot, SearchSourceRegistry, unused settings/tool fields, dead ToolRegistry methods, dead command APIs
- **Inlined Resolvers**: ModelResolver and PathResolver inlined into BaseSettings (`resolvers.py` now contains only constants)
- **HITL Consolidation**: Merged `hitl/` package into single `tools/hitl_tools.py`; removed `create_checkpoint` tool
- **Persistence Hardening**: Extracted `sanitize_filename` utility, hardened atomic writes in `persistence/_utils.py`
- **Test Mocks Relocated**: MockEmbeddingService and MockVectorStore moved to `knowledge_base/_mocks.py`

### Fixed
- Broken example demos: updated stale imports in arxiv_demo, fileops_demo, shell_demo, websearch_demo
- Disruptive `logger.error` in background init bypassing CLI UI
- Research demo: removed stale README, trimmed prompt bloat

### Removed
- `create_checkpoint` tool (HITL simplified to `request_approval` only)
- `SearchSourceRegistry` class (unused abstraction)
- `StateSnapshot`, `ToolCallRecord` data classes (unused)
- 3 unused conftest test fixtures

## [0.4.2] - 2026-02-08

### Added
- **Claude Model Support**: Auto-switch to LangGraph orchestrator for Anthropic models
- **Tool Result Summaries**: Meaningful one-liners for 18 tools instead of generic "Returned N fields"

### Changed
- **LangGraph Native ToolNode**: Replaced custom tool node with LangChain's native ToolNode
- **Workflow Manager Decomposition**: Extracted cohesive collaborators from workflow managers
- **Message Processor Dispatch**: Extracted event handlers into dispatch table
- **Tool Module Split**: Split monolithic standard.py into domain-specific tool modules
- **Code Cleanup**: Deleted re-export shim, moved adk_manager into adk/, renamed context accessors
- **Atomic File Writes**: write_file and edit_file now use atomic writes

### Fixed
- `diff_compare` tool producing ugly dict repr for summary field

## [0.4.1] - 2026-02-08

### Changed

- **Python Executor Subprocess Isolation**: Moved code execution to subprocess with security hardening (resource limits, restricted builtins)

### Fixed

- Suppressed Google GenAI SDK non-text parts warning

## [0.4.0] - 2026-02-07

### Added

- **Task Management System**: `save_tasks`/`get_tasks` tools backed by `TaskStore` with flat JSON and atomic writes (`src/agentic_cli/tools/task_tools.py`)
- **Integration Tests**: Comprehensive ADK and LangGraph workflow pipeline tests (`tests/integration/`)
- **PDF Text Extraction**: arXiv PDF extraction in `web_fetch` tool, arXiv specialist sub-agent
- **Prompt Caching**: Claude model prompt caching and LLM usage tracking in LangGraph
- **Graceful 429 Handling**: Rate limit detection with user retry prompt and configurable delay

### Changed

- **Simplified Memory**: 5 tools → 2 (`save_memory`/`search_memory`), following Claude Code pattern
- **Simplified Planning**: 7 tools → 2 (`save_plan`/`get_plan`), backed by `PlanStore` (flat markdown)
- **Simplified HITL**: 5 tools → 2 (`request_approval`/`create_checkpoint`), async/blocking via workflow manager
- **Store Consolidation**: Merged store packages into corresponding tool files
- **Tools Review**: Standardized error handling (`{"success": bool}` dicts), improved descriptions, removed deprecated `ToolCategory` values
- **HITL Deadlock Fix**: Direct async callback instead of Future-based pattern for user input
- **Choice Dialog**: Switched from horizontal buttons to vertical radio list (`dropdown_dialog`)
- **Unified Tool Registration**: All 34 tools registered through consistent pattern
- **ContextVar Fix**: Fixed reset bug, deduplicated `_workflow_context`, removed dead modules
- **Task Progress Display**: Fixed stale display, auto-cleanup between messages, plan checkboxes from PlanStore
- **Research Demo**: Updated with task tools, removed app-specific tools, fixed Gemini API compatibility

### Fixed

- `ask_clarification` deadlock when prompting user during workflow
- Stale task progress display between messages
- ContextVar reset bug in workflow context

## [0.3.3] - 2026-02-04

### Added

- **Shell Security Architecture**: Modular shell executor with 8-layer defense-in-depth security
  - Input preprocessing with encoding/obfuscation detection
  - Command tokenization and classification
  - Path analysis and sandboxing
  - Risk assessment with HITL approval workflows
  - Comprehensive audit logging
  - **Note**: Shell tool is disabled by default pending security validation
- **File Operation Tools**: New categorized file tools with permission levels
  - READ tools (safe): `read_file`, `grep`, `glob`, `list_dir`, `diff_compare`
  - WRITE tools (caution): `write_file`, `edit_file`
- **Feature Demo Scripts**: New examples for arxiv, fileops, memory, planning, shell, and websearch

### Changed

- **File Operations Refactoring**: Replaced monolithic `file_manager` with distinct, categorized tools
- **Tool Registry**: Added `PermissionLevel` enum for tool categorization (SAFE, CAUTION, DANGEROUS)

### Removed

- Deprecated `file_manager` tool (replaced by new file operation tools)

## [0.3.2] - 2026-02-01

### Added

- **Web Fetch Tool**: Full-featured web content fetching with LLM summarization
  - HTML-to-Markdown conversion with html2text
  - Robots.txt compliance checking
  - SSRF protection and URL validation
  - Caching and redirect handling
- **Web Search Tool**: Pluggable web search with backend abstraction
- **arXiv Integration**: Enhanced arXiv search with rate limiting, caching, advanced query options, and paper analysis tools
- **LLM Event Logging**: Debug logging for model interactions
- **Task Progress Events**: `verbose_thinking` setting for detailed task progress display

### Changed

- **CLI Architecture Refactoring**:
  - Extracted `WorkflowController` and `MessageProcessor` from `BaseCLIApp` for better separation of concerns
  - Added `background_init` context manager to `WorkflowController`
  - Added public query methods to managers to reduce command-workflow coupling
- **BaseWorkflowManager**: Moved shared implementations from ADK/LangGraph managers to base class
- **Code Quality**: Added enums for string literals, improved `TaskGraph` encapsulation
- **Settings**: Use app-specific paths and generic settings application

### Fixed

- Circular import in workflow module
- Web search tool integration issues
- arXiv cache unbounded growth (added size limit)
- Webfetch redirect response structure alignment with spec

## [0.3.1] - 2026-01-28

### Added

- **Task Progress Display**: Thinking box now shows dynamic task progress with status icons (◐ ☐ ✓ ✗)
- `TASK_PROGRESS` event type for signaling task graph updates
- `TaskGraph.to_compact_display()` for condensed status display

### Changed

- **Background Initialization**: Workflow manager now initializes services in background, eliminating first-message lag
- Simplified LangGraph imports - removed `_import_langgraph` helper in favor of direct imports

## [0.3.0] - 2025-01-27

### Added

- **Memory System** with 3-tier architecture:
  - `WorkingMemory` - Session-scoped context with tags and serialization
  - `LongTermMemory` - Persistent memory with knowledge base references
  - `MemoryManager` - Unified interface for working and long-term memory
  - Memory tools (`working_memory_tool`, `long_term_memory_tool`)
- **Planning System**:
  - `TaskGraph` - Work plan management with dependencies and status tracking
  - `TaskStatus` enum for pending/in_progress/completed/blocked states
  - `Task` dataclass with subtasks, dependencies, and metadata
- **Human-in-the-Loop (HITL) System**:
  - `ApprovalManager` - Configurable approval gates with auto-approve patterns
  - `CheckpointManager` - Review checkpoints with continue/edit/regenerate/abort actions
  - `HITLConfig` and `ApprovalRule` for configuration
- **New Tools**:
  - `shell_executor` with safety controls (blocks dangerous commands)
  - `file_manager` with read/write/list/copy/move/delete operations
  - `diff_compare` with unified/side-by-side/summary modes
- New tool categories: `MEMORY`, `PLANNING`, `SYSTEM`
- Framework-provided tools with auto-detection
- Layered JSON settings persistence with organized mixins
- `research_demo` example showcasing memory, planning, and file operations

### Changed

- **LangGraph Module Reorganization**:
  - Moved to dedicated `workflow/langgraph/` submodule
  - Added `persistence/` for checkpointers and stores
  - Added `tools/` for shell and file search utilities
- **Simplified LangGraphWorkflowManager**:
  - Removed dead middleware module (~400 lines)
  - Use explicit provider instantiation (GenAI for Gemini, not VertexAI)
  - Simplified model creation with thinking support for Claude and Gemini
- **BaseCLIApp Simplification**:
  - Constructor-based configuration instead of method overrides
  - `AppInfo` is now a constructor parameter

### Fixed

- LangGraph no longer requires `langchain-google-vertexai` package
- Explicit provider detection prevents VertexAI initialization errors

## [0.2.0] - 2025-01-25

### Added

- LangGraph as pluggable orchestration backend (`LangGraphWorkflowManager`)
- `create_workflow_manager_from_settings()` factory function for auto-selecting orchestrator
- Thinking level support for LangGraphWorkflowManager (Anthropic and Google models)
- `log_activity` setting for optional conversation activity logging
- `hello_langgraph.py` example demonstrating LangGraph orchestration
- Comprehensive README documentation with architecture, examples, and API reference

### Changed

- Renamed `WorkflowManager` to `GoogleADKWorkflowManager` for clarity
- Replaced custom retry logic with framework built-in mechanisms (ADK HttpRetryOptions, LangGraph RetryPolicy)
- Removed `ConversationMemory` in favor of native framework session/state management
- Gemini 3 Pro thinking level now falls back to HIGH when MEDIUM is requested (Pro only supports LOW/HIGH)

### Fixed

- LangGraph compatibility issues with content block extraction
- Thinking level configuration for Gemini 3 Pro models

## [0.1.2] - 2026-01-24

### Added

- Added `apply_settings()` method to `BaseCLIApp` for centralized settings application
- Added `settings_command.py` module for cleaner separation of concerns
- Added `resolvers.py` with centralized model/embedding resolution logic
- Added `config_mixins.py` with reusable config traits (ModelConfigMixin, EmbeddingConfigMixin)
- Added `workflow/event_processor.py` for focused event handling
- Added `workflow/session_handler.py` for session management
- Added `workflow/retry.py` for retry logic with backoff
- Added `workflow/memory.py` for conversation memory management
- Added `SlashCommandCompleter` for improved CLI autocomplete (only triggers on `/`)

### Changed

- Refactored `SettingsCommand` to use `SettingsDialog` with `DropdownItem` and `InlineSelectItem`
- Extracted `SettingsCommand` from `builtin_commands.py` to dedicated `settings_command.py`
- Refactored `WorkflowManager` into focused helper classes
- Moved `llm/thinking.py` to `workflow/thinking.py`
- Settings dialog now shows descriptions for model and thinking effort options
- CLI now uses `complete_while_typing` for responsive autocomplete
- Sorted command completions alphabetically

### Fixed

- Fixed settings dialog display issues (cursor position, screen artifacts)

### Removed

- Removed `tools/resilience.py` (unused retry/circuit breaker code)
- Removed `tools/search.py` (unused web search client - use `google_search_tool` from ADK)
- Removed `WebSearchSource` from knowledge_base (use `google_search_tool` directly)
- Removed `llm/` package (consolidated into workflow)
- Removed short command aliases (h, ?, cls, st, q) to reduce completion noise
- Removed custom `DIALOG_STYLE` in favor of `thinking-prompt` built-in dialog styling

## [0.1.1] - 2025-01-20

### Added

- Initial public release with core CLI framework
- `BaseCLIApp` for building agentic CLI applications
- `WorkflowManager` for Google ADK integration
- Knowledge base with vector search
- Safe Python executor for code execution

## [0.1.0] - 2025-01-15

### Added

- Initial development release
