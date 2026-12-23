/* Disruption Agentic Lab — interactive site logic (no dependencies). */
"use strict";

/* ---------------- workflow nodes ---------------- */
const NODES = [
  {
    id: "extract", en: "extract", title: "استخراج اختلال با LLM",
    who: "LLM (هر مدل سازگار با OpenAI، یا fallback قاعده‌ای آفلاین)",
    desc: "پیام خام اپراتور — فارسی، انگلیسی یا ترکیبی، حتی شامل چند اختلال هم‌زمان — به یک سیگنال ساخت‌یافته تبدیل می‌شود: نوع هر اختلال، شناسه گره/یال/وسیله (از کاتالوگ شبکه)، مدت و شدت، احتمال حضور، اکشن پیشنهادی و مهم‌تر از همه نقل‌قول شاهد از متن پیام.",
    io: "message + network catalog → Signal{disruptions[]}",
    fail: "خروجی غیرقابل‌پارس یا abstain → سیگنال «نمی‌دانم»؛ Gate آن را به انسان ارجاع می‌دهد. LLM هرگز مستقیماً طرح اجرا نمی‌کند.",
  },
  {
    id: "verify", en: "verify", title: "راستی‌آزمایی قطعی (گاردریل ضد توهم)",
    who: "کد قطعی — LLM هیچ نقشی ندارد",
    desc: "هر استخراج مکانیکی چک می‌شود: نقل‌قول شاهد باید verbatim در پیام باشد وگرنه اختلال حذف می‌شود؛ شناسه‌ای که در کاتالوگ شبکه نباشد ساخته LLM است و null می‌شود. خطای سخت (hallucination) تا دو تلاش به خود LLM برمی‌گردد تا اصلاح کند (حلقه خوداصلاحی گراف).",
    io: "Signal → Signal پالوده + VerificationResult{confidence, needs_review, hard_fail}",
    fail: "حرف تعریف «A» در انگلیسی هرگز گره نیست؛ مکان نامعلوم یعنی ارجاع اجباری به انسان، نه حدس.",
  },
  {
    id: "plan", en: "plan", title: "تولید و بهینه‌سازی طرح بازیابی",
    who: "کد قطعی (قالب‌ها + حل‌کننده CP-SAT)؛ LLM فقط اکشن پیشنهادی‌اش را مرتب می‌کند",
    desc: "برای هر فروشگاه آسیب‌دیده طرح‌های wait / reroute / backup / split ساخته می‌شود (با تحویل پایه بقیه فروشگاه‌ها) و یک طرح حل‌شده با CP-SAT که در آن انتخاب وسیله، مبدأ و مسیر هم‌زمان تصمیم گرفته می‌شود. مقدار برنامه‌ریزی‌شده با ضریب ایمنی مشتق از ε سیاست محاسبه می‌شود تا قید شانس از ابتدا شدنی باشد.",
    io: "Signal + Network → لیست RecoveryPlan (با دلایل عدم امکان هر طرح ناموفق)",
    fail: "ظرفیت هر سفر (وسیله و یال) در checker enforce می‌شود؛ طرح نامعتبر هرگز وارد شبیه‌سازی نمی‌شود.",
  },
  {
    id: "simulate", en: "simulate", title: "شبیه‌سازی تصادفی و ارزیابی",
    who: "کد قطعی — Monte Carlo + SimPy روی یک مجموعه سناریوی مشترک (CRN)",
    desc: "هر اختلال با احتمال خودش فعال می‌شود (مدل‌سازی واقعی هم‌زمانی). زمان سفر هر یال از توزیع لگ‌نرمال با میانگین و انحراف واقعی همان یال می‌آید، تقاضا هم لگ‌نرمال است، و یک عامل مشترک باعث می‌شود بدبیاری‌ها با هم رخ دهند. خروجی هر طرح: هزینه، تأخیر، CVaR95 دقیق دُم، سطح سرویس و احتمال کمبود سرویس.",
    io: "plans + scenarios → PlanEvaluation[] + علامت‌گذاری Pareto",
    fail: "اثرات اختلال (انسداد، تأخیر تأمین‌کننده از مبدأ supplier، خرابی وسیله مشخص) داخل همان تایم‌لاین شبیه‌ساز اعمال می‌شود — همان تایم‌لاینی که هزینه قطعی از آن می‌آید.",
  },
  {
    id: "decide", en: "decide", title: "امتیاز ریسک مدل تصمیم (مشاوره‌ای)",
    who: "مدل تصمیم خارجی (مثلاً سرویس Jev-گونه) یا امتیازدهنده محلی شفاف",
    desc: "از روی метрик‌های شبیه‌سازی و اطمینان استخراج، یک احتمال «ناایمن‌بودن طرح» می‌دهد. این امتیاز نامتقارن است: فقط می‌تواند طرحِ قبول‌شده را هم به بازبینی انسانی بفرستد؛ نمی‌تواند طرح ردشده توسط سیاست را تصویب کند و خرابی‌اش به امتیازدهنده محلی برمی‌گردد.",
    io: "PlanEvaluation features → unsafe_probability ∈ [0,1]",
    fail: "سرویس خارجی قطع شود → fallback محلی شفاف، و در trace ثبت می‌شود؛ ایمنی هرگز به دسترس‌بودن یک API وابسته نیست.",
  },
  {
    id: "gate", en: "gate", title: "گیت سیاست ازپیش‌ثبت‌شده",
    who: "کد قطعی — تنها مرجع مجاز تصویب اجرا",
    desc: "آستانه‌ها در policy.json از قبل از بنچمارک commit شده‌اند (tail risk، حداقل سرویس، قید شانس P(SL<0.95)≤0.10، CVaR95 و…). قواعد اجباری جدا از метрик‌ها عمل می‌کنند: استخراج نامطمئن، نوع unknown، مکان نامعلوم یا اطمینان پایین یعنی HUMAN_REVIEW حتی اگر طرحی پاس شده باشد.",
    io: "evaluations + verification + decision scores → AUTO_APPROVE | HUMAN_REVIEW | BLOCK (+ دلایل عددی)",
    fail: "هیچ طرح پاس‌شده‌ای نباشد و همه به‌شدت ناایمن باشند → BLOCK. کمترین‌بدترین طرح با معیار (تعداد تخلف، سپس امتیاز) انتخاب می‌شود، نه فقط امتیاز هزینه.",
  },
  {
    id: "human", en: "human interrupt", title: "اینتراپت واقعی انسانی",
    who: "انسان — با interrupt() واقعی LangGraph",
    desc: "وقتی Gate بازبینی می‌خواهد و حالت تعاملی فعال است، گراف دقیقاً در همین نود متوقف می‌شود؛ اپراتور approve / reject / override می‌دهد و گراف با resume از همان‌جا ادامه پیدا می‌کند. وضعیت checkpoint در حافظه گراف نگه داشته می‌شود.",
    io: "interrupt{gate_outcome, selected_plan, reasons} → resume{decision, override_plan_id?}",
    fail: "بدون --interactive گراف متوقف نمی‌شود و طرح منتخب با وضعیت awaiting_human_review برمی‌گردد تا سیستم خارجی آن را به اپراتور بدهد.",
  },
  {
    id: "explain", en: "explain → finish", title: "توضیح و پایان‌بندی",
    who: "قالب قطعی (پیش‌فرض) یا LLM روی «فقط واقعیت‌های ساخت‌یافته»",
    desc: "دلیل تصمیم به زبان انسانی ساخته می‌شود. اگر توضیح LLM خواسته شود، فقط اعداد واقعیِ ارزیابی به او داده می‌شود و خروجی‌اش باید شناسه طرح منتخب واقعی را ذکر کند وگرنه قالب قطعی جایگزین می‌شود. سپس وضعیت نهایی اجرا (auto/approved/overridden/blocked) ثبت و audit نوشته می‌شود.",
    io: "gate + evaluations → explanation + status + executed_plan_id",
    fail: "توضیح هرگز تصمیم را عوض نمی‌کند؛ فقط آن را قابل‌ممیزی می‌کند.",
  },
];

/* ---------------- project files ---------------- */
const FILES = [
  // هسته ایجنت و LLM
  { g: "هسته ایجنت و LLM", p: "src/disruption_lab/agent.py", t: "گراف LangGraph ورک‌فلو", d: "ارکستراسیون کل سیستم به‌صورت StateGraph: نودهای extract تا explain، حلقه خوداصلاحی بعد از verify، و اینتراپت انسانی با resume. پرووایدرها در closure نودها هستند نه در state، تا checkpoint قابل سریال‌سازی بماند.", why: "قلب معماری ایجنتیک؛ جایگزین pipeline دستی و پراکنده v2.", k: ["build_graph", "DisruptionAgent.run/resume", "run_agent", "run_from_signal"] },
  { g: "هسته ایجنت و LLM", p: "src/disruption_lab/llm.py", t: "پرووایدرهای استخراج LLM + fallback آفلاین", d: "سه مسیر: مدل چت LangChain (ChatOpenAI روی هر endpoint سازگار با OpenAI ازجمله Ollama لوکال)، آداپتر HTTP ساده، و پارسر قاعده‌ای شفاف آفلاین. پرامپت شامل کاتالوگ شناسه‌های شبکه است تا مدل مجبور به انتخاب از واژگان بسته باشد.", why: "تعویض مدل/ارائه‌دهنده فقط با کانفیگ؛ بدون مدل هم سیستم کامل آفلاین کار می‌کند.", k: ["LangChainChatProvider", "HttpChatProvider", "RuleFallbackProvider", "provider_from_env"] },
  { g: "هسته ایجنت و LLM", p: "src/disruption_lab/verification.py", t: "راستی‌آزمای قطعی (گاردریل)", d: "نقل‌قول شاهد هر اختلال باید verbatim در پیام باشد وگرنه حذف می‌شود؛ شناسه ناموجود در شبکه null + retry یا ارجاع به انسان. اطمینان استخراج را برای Gate خلاصه می‌کند.", why: "مرز اعتماد: خروجی LLM تا عبور از این چک هیچ اثر عملی ندارد — ضدتوهمِ ساختاری.", k: ["verify_signal", "VerificationResult"] },
  { g: "هسته ایجنت و LLM", p: "src/disruption_lab/models.py", t: "قرارداد داده دامنه (Pydantic)", d: "سیگنال چندبرچسبی (لیست اختلال‌ها با احتمال حضور و شاهد)، شبکه (گره/یال/وسیله)، طرح، ارزیابی و تصمیم Gate. اعتبارسنجی گراف و یکتایی شناسه‌ها همین‌جا انجام می‌شود.", why: "یک قرارداد تایپ‌شده واحد برای همه ماژول‌ها؛ منشأ باگ‌های خاموش v2 در این لایه بسته شده است.", k: ["Signal", "NetworkState", "RecoveryPlan", "PlanEvaluation"] },
  { g: "هسته ایجنت و LLM", p: "src/disruption_lab/__init__.py", t: "شناسنامه پکیج", d: "نسخه پکیج (هم‌عدد با pyproject) و توضیح کوتاه ماژول.", why: "هم‌خوانی نسخه برای جلوگیری از ناهماهنگی v2.", k: ["__version__"] },
  // مدل‌سازی و بهینه‌سازی
  { g: "مدل‌سازی و بهینه‌سازی", p: "src/disruption_lab/planner.py", t: "تولید طرح + بهینه‌سازی CP-SAT", d: "قالب‌های wait/reroute/backup/split برای هر فروشگاه آسیب‌دیده + طرح حل‌شده CP-SAT که در آن وسیله، مبدأ و مسیر هم‌زمان انتخاب می‌شوند. یک تابع هزینه واحد (base + tardiness) برای CP-SAT و greedy. ظرفیت هر سفر (وسیله و یال) و ضریب ایمنی تقاضا مشتق از ε سیاست.", why: "اصلی‌ترین اصلاح مدل‌سازی نسبت به v2: معنای واحد ظرفیت و انتخاب مسیر به‌عنوان تصمیم.", k: ["generate_plans", "solve_assignment", "safety_factor", "check_plan"] },
  { g: "مدل‌سازی و بهینه‌سازی", p: "src/disruption_lab/graph.py", t: "مسیرها و تعریف مشترک انسداد", d: "شمارش مسیرهای ساده روی گراف واقعی شبکه (تا عمق ۴ یال) و تنها تعریف «کدام یال‌ها به‌خاطر یک اختلال بسته‌اند» که planner و simulator هر دو از آن استفاده می‌کنند.", why: "جلوگیری از واگرایی معنای «مسدود» بین برنامه‌ریز و شبیه‌ساز — یک باگ کلاسیک v2.", k: ["simple_paths", "blocked_edges_for_disruption"] },
  { g: "مدل‌سازی و بهینه‌سازی", p: "src/disruption_lab/pareto.py", t: "جبهه پارتو و امتیاز انتخاب", d: "علامت‌گذاری غیرمغلوب‌ها روی پنج هدف (هزینه، CVaR، ریسک دُم، کمبود، سرویس) و امتیاز خطی پس از قیود سخت با وزن‌های مشتق‌شده از اقتصاد شبکه و پارامترهای سیاست.", why: "انتخاب داخل مجموعه پاس‌شده شفاف و قابل تنظیم است، بدون اینکه وزن‌ها Gate را دور بزنند.", k: ["mark_pareto", "derive_selection_weights", "selection_score"] },
  // شبیه‌سازی و ریسک
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/scenarios.py", t: "سناریوساز تصادفی چندبرچسبی", d: "هر اختلال مستقل با احتمال خودش فعال می‌شود (هم‌زمانی واقعی). زمان سفر هر یال لگ‌نرمال با میانگین/SD خود یال است و یک عامل مشترک، بدبیاری‌ها را همبسته می‌کند.", why: "اصلاح خطای مفهومی v2 که «عدم قطعیت نوع اختلال» را با «وقوع هم‌زمان» یکی می‌گرفت.", k: ["generate_scenarios", "ActiveDisruption", "ScenarioDraw"] },
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/simulation.py", t: "شبیه‌ساز SimPy + تایم‌لاین قطعی مشترک", d: "اجرای رویدادگسسته هر طرح زیر هر سناریو با ظرفیت هر سفر، برگشت deadhead، صف اسکله، اثرات اختلال و CVaR95 دقیق (فرم Rockafellar–Uryasev کسری). همان تایم‌لاین در estimate_arrivals هزینه قطعی و replanning را هم می‌سازد.", why: "یک مدل هزینه/زمان واحد؛ تست برابری deterministic و sim تضمینش می‌کند.", k: ["simulate_plan_scenario", "estimate_arrivals", "compute_cvar", "summarize_reps"] },
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/gate.py", t: "سیاست ریسک و Gate قطعی", d: "Policy از فایل JSON ازپیش‌ثبت‌شده + قواعد اجباری ارجاع (unknown، مکان نامعلوم، اطمینان پایین). مدل تصمیم فقط escalate می‌کند. انتخاب کمترین‌بدترین با «کمترین تخلف، بعد امتیاز».", why: "مرجع نهایی و تنها مجازِ تصویب اجرا؛ آستانه‌ها قبل از نتیجه commit شده‌اند، نه بعد از آن.", k: ["Policy", "load_policy", "evaluate_gate"] },
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/decision.py", t: "پرووایدرهای مدل تصمیم (مشاوره‌ای)", d: "امتیازدهنده محلی شفاف با فرمول مستند، یا هر سرویس HTTP از نوع decisions (مثل Jev). قرارداد تک‌عددیِ احتمال ناایمنی؛ خرابی سرویس به fallback محلی برمی‌گردد و در trace ثبت می‌شود.", why: "استفاده امن از مدل تصمیم: قدرت escalate دارد، قدرت تصویب ندارد.", k: ["LocalDecisionScorer", "HttpDecisionProvider", "score_with_fallback"] },
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/feedback.py", t: "فیدبک یادگیری از نتایج واقعی", d: "JSONL فقط‌افزودنی که realised_outcome در آن مشاهده واقعی اپراتور را اجباری می‌کند؛ پیش‌بینی در فیلد جدا برای امتیازدهی پارسر نگه داشته می‌شود. به‌روزرسانی بیزی مدت اختلال با واریانس مشاهده صریح.", why: "بستن حلقه خودتأییدکننده v2 که پیش‌بینی خودش را به‌عنوان داده وارد posterior می‌کرد.", k: ["record_realized_outcome", "update_duration_posterior"] },
  { g: "شبیه‌سازی و ریسک", p: "src/disruption_lab/replanning.py", t: "بازبرنامه‌ریزی رویدادمحور", d: "با رسیدن رویداد جدید، تحویل‌های کامل/درراه را با همان تایم‌لاین قطعی شبیه‌ساز جدا می‌کند، موجودی و مکان/آمادگی وسیله را به‌روز می‌کند و برای تقاضای باقی‌مانده دوباره Gate می‌گیرد؛ تقاضای صفر یعنی no_action_needed نه BLOCK.", why: "تداوم واقعی عملیات بدون دوباره‌کاری و بدون ارسال مضاعف.", k: ["replan", "ReplanOutcome"] },
  // زیرساخت و رابط
  { g: "زیرساخت و رابط", p: "src/disruption_lab/cli.py", t: "رابط خط فرمان", d: "دستورهای demo (با خروجی خلاصه اپراتوری پیش‌فرض و --format json)، parse، benchmark، sensitivity و doctor برای تشخیص وضعیت پرووایدرها. اینتراپت انسانی از همین‌جا پاسخ داده و گراف resume می‌شود.", why: "ورود عملیاتی سیستم؛ همین CLI داخل Docker هم entrypoint است.", k: ["main", "format_summary", "_cmd_demo", "_cmd_doctor"] },
  { g: "زیرساخت و رابط", p: "src/disruption_lab/benchmark.py", t: "بنچمارک اسلیم با گزارش صادقانه", d: "پنج بازو با سیاست ازپیش‌ثبت‌شده، seed جدا برای تصمیم و ارزیابی، فاصله اطمینان bootstrap زوجیِ اختلاف هزینه، معیار ناایمنی روی repهای held-out و گزارش همه splitهای پارسر. هر پلن یک بار شبیه‌سازی می‌شود.", why: "جلوگیری از cherry-picking و تنظیم آستانه پس‌ازدید که اعتبار بنچمارک v2 را می‌گرفت.", k: ["run_benchmark", "_paired_bootstrap_ci"] },
  { g: "زیرساخت و رابط", p: "pyproject.toml", t: "تعریف پروژه و وابستگی‌ها", d: "وابستگی‌های هسته (pydantic، numpy، simpy، langgraph) و اکستراهای solver/llm/bench/dev با سقف نسخه بالا؛ entry point دستور disruption-lab. درس گرفته از شکستن PuLP در v2: همه نسخه‌ها upper bound دارند.", why: "نصب یک‌دست و بازتولیدپذیر؛ انتخاب اکسترا یعنی انتخاب سطح قابلیت.", k: ["project.scripts", "optional-dependencies"] },
  { g: "زیرساخت و رابط", p: "Dockerfile", t: "بسته‌بندی استقرار", d: "تصویر slim پایتون که پکیج را با solver و llm نصب می‌کند و دمو را به‌عنوان entrypoint اجرا می‌کند.", why: "استقرار بدون دردسر محیط؛ همان CLI، همان خروجی.", k: ["ENTRYPOINT disruption-lab"] },
  { g: "زیرساخت و رابط", p: ".env.example", t: "قالب تنظیمات محیطی", d: "متغیرهای مدل زبانی (مدل، base URL، کلید) و سرویس تصمیم؛ خالی‌گذاشتن‌شان یعنی حالت کاملاً آفلاین.", why: "تعویض ارائه‌دهنده LLM/تصمیم فقط با کانفیگ، بدون تغییر کد و بدون commit کلید.", k: ["DISRUPTION_LAB_LLM_*", "DISRUPTION_LAB_DECISION_*"] },
  { g: "زیرساخت و رابط", p: ".github/workflows/ci.yml", t: "یکپارچه‌سازی مداوم", d: "نصب با اکستراهای solver و llm، لینت Ruff و اجرای تست‌ها — همه آفلاین با مدل چت جعلی و fallback قاعده‌ای.", why: "تضمین اینکه هر تغییر، گراف و گاردریل‌ها را نمی‌شکند.", k: ["pytest -q", "ruff check"] },
  // تست و داده
  { g: "تست و داده", p: "tests/test_agent_workflow.py", t: "تست گراف و رگرسیون‌های کلیدی", d: "retry خوداصلاحی LangGraph با FakeListChatModel، اینتراپت و resume انسانی، نبودِ node برای «A truck…»، inflectionهای surged/delayed، چنداختلالی و قالب خلاصه CLI.", why: "قفل‌کردن رفتار ایجنتیک و باگ‌های بحرانی v2 در تست.", k: ["test_langgraph_self_correction_retry", "test_langgraph_human_interrupt_and_resume"] },
  { g: "تست و داده", p: "tests/test_core_fixes.py", t: "تست اصلاحات مدل‌سازی و ریسک", d: "راستی‌آزمایی شاهد/شناسه، ظرفیت یال، استفاده واقعی از travel_sd، تأخیر تأمین‌کننده از مبدأ supplier، برابری deterministic و sim، CVaR کسری، جدایی پیش‌بینی/مشاهده در فیدبک، fallback مدل تصمیم و smoke بنچمارک.", why: "هر اصلاح v2 یک تست دارد؛ ریفکتورها هم با همین تست‌ها بی‌رفتارماندن‌شان ثابت می‌شود.", k: ["test_edge_capacity_enforced_by_checker", "test_deterministic_cost_matches_zero_variance_simulation"] },
  { g: "تست و داده", p: "data/parser_messages_fa_en.csv", t: "دیتاست پیام پارسر (قالب‌محور)", d: "۱۲۰ پیام فارسی/انگلیسی با splitهای train/validation/test برای سنجش استخراج — همه splitها در بنچمارک گزارش می‌شوند.", why: "بنچمارک شفاف پارسر؛ دقت کلی fallback روی این فایل در گزارش‌ها پنهان نمی‌شود.", k: ["split", "true_type", "language"] },
  { g: "تست و داده", p: "data/parser_messages_ood_fa_en.csv", t: "دیتاست خارج از قالب (OOD)", d: "۴۰ پیام دست‌نویس خارج از قالب‌های آموزشی برای سنجش تعمیم پارسر/LLM.", why: "جلوگیری از خوش‌بینی کاذبِ تستِ هم‌قالب.", k: ["ood_test"] },
  { g: "تست و داده", p: "data/README.md", t: "توضیح دیتاست‌ها", d: "منشأ مصنوعی داده‌ها و قرارداد گزارش همه splitها.", why: "صداقت منشأ داده برای داور و خواننده.", k: [] },
  // مثال و خروجی
  { g: "مثال و خروجی", p: "examples/network.json", t: "شبکه نمونه لجستیک", d: "یک supplier، یک depot، یک hub و چهار فروشگاه با یال‌های دوطرفه‌محور، ظرفیت یال، میانگین/SD زمان سفر و دو وسیله. چندمبدأبودن عمداً برای نشان‌دادن قابلیت واقعی شبکه است.", why: "ورودی استاندارد دمو، تست و بنچمارک.", k: ["nodes", "edges", "vehicles", "demand_cv"] },
  { g: "مثال و خروجی", p: "examples/policy.json", t: "سیاست ریسک ازپیش‌ثبت‌شده", d: "آستانه‌های Gate (ε=0.10 برای قید شانس سرویس و…) که قبل از تولید نتایج commit شده‌اند و در خروجی بنچمارک verbatim ثبت می‌شوند.", why: "ضد cherry-picking: سیاست قبل از نتیجه، نه بعد از آن.", k: ["max_shortfall_prob", "max_tail_risk", "decision_abstain_probability"] },
  { g: "مثال و خروجی", p: "examples/message_en.txt", t: "پیام نمونه انگلیسی", d: "مسدودی مسیر فروشگاه B به‌مدت شش ساعت — سناریوی استاندارد دمو و تست‌ها.", why: "شروع سریع و بازتولیدپذیر برای هر خواننده.", k: [] },
  { g: "مثال و خروجی", p: "examples/message_fa.txt", t: "پیام نمونه فارسی", d: "معادل فارسی پیام انگلیسی با ارقام/حروف فارسی؛ خروجی استخراج باید با نسخه انگلیسی یکسان باشد.", why: "اثبات برابری دوزبانه روی یک ورودی هم‌معنا.", k: [] },
  { g: "مثال و خروجی", p: "examples/message_multi_en.txt", t: "پیام چنداختلالی", d: "مسدودی + خرابی وسیله + جهش تقاضا در یک پیام؛ برای نمایش مدل‌سازی هم‌زمان و ارجاع درست به انسان.", why: "نمایش توان اصلی v3 در برابر محدودیت تک‌برچسبی v2.", k: [] },
  { g: "مثال و خروجی", p: "results/benchmark.json", t: "خروجی ماشین‌خوان بنچمارک", d: "پروتکل کامل (شامل policy عینی)، خلاصه بازوها با CI زوجی و метрик‌های پارسر همه splitها.", why: "مبنای عددهای جدول‌های README و همین سایت؛ قابل بازتولید با یک دستور.", k: ["protocol.policy", "arms", "parser_metrics"] },
  { g: "مثال و خروجی", p: "results/benchmark.md", t: "گزارش متنی بنچمارک", d: "جدول خوانای بازوها و دقت پارسر به‌ازای هر split/زبان، تولیدشده توسط خود بنچمارک.", why: "خواندن سریع نتیجه بدون بازکردن JSON.", k: [] },
  { g: "مثال و خروجی", p: "results/benchmark_summary.csv", t: "خلاصه CSV بازوها", d: "همان جدول برای صفحه‌گسترده و تحلیل بیرونی.", why: "قابلیت استفاده پژوهشی/گزارش‌گیری.", k: [] },
  { g: "مثال و خروجی", p: "results/benchmark_scenarios.csv", t: "ریز اپیزودهای بنچمارک", d: "حقیقت هر اپیزود و خروجی پارسر روی آن (نوع، گره، مدت، درستی) برای ممیزی خطاهای استخراج.", why: "شفافیت: می‌توان دید Gate کِی و چرا به‌خاطر پارسر escalate کرده است.", k: ["true_type", "parsed_top_type", "correct"] },
  // مستندات و سایت
  { g: "مستندات و سایت", p: "docs/workflow.md", t: "طراحی کامل ورک‌فلو", d: "قرارداد نودبه‌نود گراف، ترتیب اقتدار، فرمول ضریب ایمنی، معنای واحد ظرفیت/هزینه و جدول حالت‌های استقرار (آفلاین/لوکال/ابری).", why: "مرجع طراحی برای خواننده فنی و داور.", k: [] },
  { g: "مستندات و سایت", p: "docs/migration-from-v2.md", t: "نگاشت مشکل v2 ← اصلاح v3", d: "جدول صریح هر ایراد v2 و اصلاح متناظرش در این ریپو، با ارجاع به تست مربوطه.", why: "قابل‌ممیزی‌بودن ادعای «اصلاح شد».", k: [] },
  { g: "مستندات و سایت", p: "docs/benchmark-protocol.md", t: "پروتکل بنچمارک", d: "قواعد ازپیش‌ثبت‌شده: سیاست قبل از نتیجه، جدایی seed تصمیم/ارزیابی، CI زوجی و گزارش همه splitها.", why: "اعتبار روش‌شناختی نتایج.", k: [] },
  { g: "مستندات و سایت", p: "docs/limitations.md", t: "محدودیت‌های صادقانه", d: "داده مصنوعی، دامنه planner، ساده‌سازی‌های شبیه‌ساز و مرز ادعای نوآوری — بدون پنهان‌کاری.", why: "خواننده دقیقاً می‌داند سیستم کجا قابل اتکا نیست.", k: [] },
  { g: "مستندات و سایت", p: "docs/index.html", t: "همین سایت تعاملی", d: "صفحه معرفی پروژه: ورک‌فلوی کلیک‌پذیر، راهنمای اجرا با دکمه کپی، فایل‌اکسپلورر همه فایل‌ها با چرایی وجودشان، نتایج و اصلاحات v2.", why: "ارائه پروژه برای انسان — داور، استاد یا کاربر فنی — بدون نیاز به خواندن کد.", k: ["#workflow", "#run", "#files", "#results"] },
  { g: "مستندات و سایت", p: "docs/site/style.css", t: "ظاهر سایت", d: "طراحی تاریک RTL، کارت‌های شیشه‌ای، نوارهای متحرک نتایج و ریسپانسیو کامل؛ بدون هیچ وابستگی خارجی (حتی فونت از CDN نمی‌آید).", why: "سایت هم مثل خود پروژه آفلاین‌پذیر و سبک است.", k: [":root", ".workflow-wrap", ".explorer"] },
  { g: "مستندات و سایت", p: "docs/site/app.js", t: "منطق تعاملی سایت", d: "داده نودهای ورک‌فلو و فایل‌های پروژه، رندر فایل‌اکسپلورر با جست‌وجو، دکمه‌های کپی دستورها، انیمیشن نمودار نتایج و هایلایت اسکرول ناوبری.", why: "تعامل بدون فریم‌ورک و بدون بیلد استپ.", k: ["NODES", "FILES", "BARS"] },
  { g: "مستندات و سایت", p: "README.md", t: "معرفی انگلیسی ریپو", d: "شروع سریع، جدول بنچمارک committed، نقشه ریپو و پیوند به مستندات طراحی.", why: "صفحه اصلی گیت‌هاب برای خواننده بین‌المللی.", k: ["Quickstart", "Demo result", "Benchmark"] },
  { g: "مستندات و سایت", p: "README_FA.md", t: "معرفی فارسی ریپو", d: "آینه فارسی README با جدول نتایج فارسی و ارجاع به همین سایت.", why: "خوانایی برای مخاطب فارسی‌زبان.", k: [] },
  { g: "مستندات و سایت", p: "LICENSE", t: "مجوز MIT", d: "اجازه استفاده، تغییر و انتشار با حفظ اعلامیه کپی‌رایت.", why: "شفافیت حقوقی استفاده مجدد.", k: [] },
  { g: "مستندات و سایت", p: ".gitignore", t: "قواعد نادیده‌گیری Git", d: "حذف کش‌ها، محیط مجازی، فایل‌های لاگ و .env از commit.", why: "تمیزی تاریخچه و جلوگیری از commit شدن کلید/API.", k: [] },
];

const BARS = [
  { label: "static_heuristic", value: 749.4, hl: false },
  { label: "deterministic_opt_only", value: 455.5, hl: false },
  { label: "sim_no_gate", value: 452.6, hl: false },
  { label: "full_system_gate", value: 452.6, hl: true },
  { label: "oracle_upper_bound", value: 453.8, hl: false },
];

/* ---------------- helpers ---------------- */
const $ = (s) => document.querySelector(s);
function normalizeFa(s) {
  return String(s)
    .replace(/[يى]/g, "ی")
    .replace(/ك/g, "ک")
    .toLowerCase();
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------------- workflow explorer ---------------- */
function renderNode(id) {
  const n = NODES.find((x) => x.id === id);
  document.querySelectorAll(".node-btn").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.node === id))
  );
  $("#nodeDetail").innerHTML = `
    <div class="fade-in">
      <h3>${esc(n.title)} <span class="tag" dir="ltr">${esc(n.en)}</span></h3>
      <p><b>اجرا توسط:</b> ${esc(n.who)}</p>
      <p style="margin-top:8px">${esc(n.desc)}</p>
      <h4>ورودی ← خروجی</h4>
      <p class="io" dir="ltr">${esc(n.io)}</p>
      <h4>وقتی خطا رخ می‌دهد</h4>
      <p>${esc(n.fail)}</p>
    </div>`;
}
function buildNodes() {
  $("#nodeButtons").innerHTML = NODES.map(
    (n, i) => `<button class="node-btn" data-node="${n.id}" role="tab" aria-pressed="${i === 0}">
      <span class="n-en" dir="ltr">${esc(n.en)}</span>
      <span class="n-title">${esc(n.title)}</span></button>`
  ).join("");
  document.querySelectorAll(".node-btn").forEach((b) =>
    b.addEventListener("click", () => renderNode(b.dataset.node))
  );
  renderNode(NODES[0].id);
}

/* ---------------- file explorer ---------------- */
let selectedFile = null;
function renderFiles(filter = "") {
  const q = normalizeFa(filter.trim());
  const groups = {};
  for (const f of FILES) {
    if (q && !normalizeFa(f.p + " " + f.t + " " + f.d + " " + f.why).includes(q)) continue;
    (groups[f.g] ||= []).push(f);
  }
  const html = Object.entries(groups)
    .map(([g, items]) => `<div class="file-group">${esc(g)}</div>` + items
      .map((f) => `<button class="file-item" data-file="${esc(f.p)}" aria-pressed="${selectedFile === f.p}">
        <span class="file-path" dir="ltr">${esc(f.p)}</span></button>`)
      .join(""))
    .join("");
  $("#fileList").innerHTML = html || '<p class="note">فایلی پیدا نشد.</p>';
  document.querySelectorAll(".file-item").forEach((b) =>
    b.addEventListener("click", () => selectFile(b.dataset.file))
  );
}
function selectFile(path) {
  selectedFile = path;
  const f = FILES.find((x) => x.p === path);
  document.querySelectorAll(".file-item").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.file === path))
  );
  $("#fileDetail").innerHTML = `
    <div class="fade-in">
      <h3 dir="ltr">${esc(f.p)}</h3>
      <p class="f-title">${esc(f.t)}</p>
      <h4>چه می‌کند؟</h4><p>${esc(f.d)}</p>
      <h4>چرا وجود دارد؟</h4><p>${esc(f.why)}</p>
      ${f.k && f.k.length ? `<h4>اجزای کلیدی</h4><p>${f.k.map((k) => `<span class="tag" dir="ltr">${esc(k)}</span>`).join(" ")}</p>` : ""}
    </div>`;
}

/* ---------------- bars ---------------- */
function buildBars() {
  const max = Math.max(...BARS.map((b) => b.value));
  $("#bars").innerHTML = BARS.map(
    (b) => `<div class="bar-row">
      <span class="bar-label">${esc(b.label)}</span>
      <span class="bar-track"><span class="bar-fill ${b.hl ? "hl" : ""}" data-w="${((b.value / max) * 100).toFixed(1)}"></span></span>
      <span class="bar-val">${b.value.toFixed(1)}</span>
    </div>`
  ).join("");
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.querySelectorAll(".bar-fill").forEach((el) => (el.style.width = el.dataset.w + "%"));
        io.disconnect();
      }
    });
  }, { threshold: 0.25 });
  io.observe($("#bars"));
}

/* ---------------- copy buttons ---------------- */
function bindCopy() {
  document.querySelectorAll(".copy[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = document.getElementById(btn.dataset.copy)?.innerText || "";
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      const old = btn.textContent;
      btn.textContent = "کپی شد ✓";
      btn.classList.add("done");
      setTimeout(() => { btn.textContent = old; btn.classList.remove("done"); }, 1600);
    });
  });
}

/* ---------------- nav scrollspy ---------------- */
function bindScrollSpy() {
  const links = document.querySelectorAll(".topbar nav a[href^='#']");
  const sections = [...links].map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
        }
      });
    },
    { rootMargin: "-40% 0px -55% 0px" }
  );
  sections.forEach((s) => io.observe(s));
}

buildNodes();
renderFiles();
selectFile(FILES.find((f) => f.p.endsWith("agent.py")).p);
buildBars();
bindCopy();
bindScrollSpy();
$("#fileSearch").addEventListener("input", (e) => renderFiles(e.target.value));
