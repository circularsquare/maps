// What a rider who has just got off at a station now and then says (T-5887), in a language of the
// station's country: nothing about finding a seat or waiting for the next train.
// These are speech in that place, the same whatever language the game is read in, so they stay out
// of messages/. Each list is written for its place and there is no fallback language: countries
// whose language changes from city to city are left out. English glosses: notes/T-8617.md.

import type { Mood } from "./faces";

/** `any`, `happy`, `tired` (after a long wait) and `sad` (on a crowded platform) never run dry
 * while `any` alone is longer than `RECENT`. */
interface Phrases extends Record<Mood | "any" | "morning" | "evening", readonly string[]> {
  /** answering the phone; `PHONE_IN` where it differs by country */
  phone?: string;
  /** morning, day, evening */
  greet?: readonly [string | null, string | null, string | null];
  /** asking the way to a line, `{line}` its name: worded so it takes no article or ending */
  line?: string;
}

const PHRASES: Record<string, Phrases> = {
  en: {
    phone: "hello?", greet: ["good morning", "good day", "good evening"], line: "where is {line}?", // i18n-ignore
    any: ["hi!", "i'm gonna be late", "which exit?", "did i lock the door?", "so hungry", "on my way!", "wait for me!", "is this my stop?", "where's my ticket?", "wrong exit, oops", "my phone's at 2%"], // i18n-ignore
    happy: ["we're here!", "that was quick", "made it!", "right on time", "smooth ride", "love this line"], // i18n-ignore
    tired: ["finally", "that took forever", "so sleepy", "i fell asleep", "my legs..."], // i18n-ignore
    sad: ["so packed", "excuse me!", "sorry, sorry", "ow, my foot", "where did you go?"], // i18n-ignore
    morning: ["need coffee", "five more minutes..."], // i18n-ignore
    evening: ["what's for dinner?", "long day", "almost home"], // i18n-ignore
  },
  ja: {
    phone: "もしもし？", greet: ["おはよう", "こんにちは", "こんばんは"], line: "{line}はどこ？", // i18n-ignore
    any: ["遅刻する！", "何番出口？", "お腹すいた", "今着いたよ", "待って！", "充電やばい", "出口まちがえた", "乗り換えどこ？", "鍵閉めたっけ？", "切符どこだっけ？", "どっち？"], // i18n-ignore
    happy: ["着いた！", "早い！", "間に合った！", "時間ぴったり"], // i18n-ignore
    tired: ["やっと着いた", "眠い…", "疲れた…", "長かった", "寝過ごした…"], // i18n-ignore
    sad: ["混んでる…", "すみません", "人すごい…", "満員だった…", "どこ行った？"], // i18n-ignore
    morning: ["あと5分寝たい", "コーヒー飲みたい"], // i18n-ignore
    evening: ["晩ごはん何にしよう", "お疲れさま！", "やっと帰れる"], // i18n-ignore
  },
  ko: {
    phone: "여보세요?", greet: ["안녕하세요", "안녕하세요", "안녕하세요"], line: "{line} 어디예요?", // i18n-ignore
    any: ["늦었다!", "몇 번 출구예요?", "배고파", "거의 다 왔어", "같이 가!", "배터리 없다…", "출구 잘못 나왔다", "어디서 갈아타요?", "문 잠갔나?", "여기 맞나?", "지금 내렸어"], // i18n-ignore
    happy: ["도착!", "벌써?", "앉아서 왔다!", "안 늦었다!"], // i18n-ignore
    tired: ["드디어", "졸려…", "다리 아파", "깜빡 졸았네", "오래 걸렸다"], // i18n-ignore
    sad: ["사람 많다…", "잠시만요", "죄송합니다", "어디 갔어?"], // i18n-ignore
    morning: ["커피 마시고 싶다", "5분만 더…", "아침 못 먹었어"], // i18n-ignore
    evening: ["저녁 뭐 먹지?", "퇴근이다!", "집에 가자"], // i18n-ignore
  },
  "zh-Hans": {
    phone: "喂？", greet: ["早上好", "你好", "晚上好"], line: "{line}在哪儿？", // i18n-ignore
    any: ["要迟到了！", "从哪个口出？", "好饿啊", "马上到！", "等等我！", "我下车了", "手机快没电了", "走错口了", "往哪边走？", "在哪儿换乘？", "我锁门了吗？"], // i18n-ignore
    happy: ["到了！", "真快", "没迟到！", "刚刚好"], // i18n-ignore
    tired: ["终于到了", "好困啊", "腿好酸", "等了好久", "差点睡着了"], // i18n-ignore
    sad: ["好挤啊", "借过一下", "不好意思", "人真多", "你在哪儿呢？"], // i18n-ignore
    morning: ["还没吃早饭", "没睡醒…"], // i18n-ignore
    evening: ["晚上吃什么？", "终于下班了", "快到家了"], // i18n-ignore
  },
  "zh-TW": {
    phone: "喂？", greet: ["早安", "你好", "你好"], line: "{line}在哪裡？", // i18n-ignore
    any: ["要遲到了！", "幾號出口？", "好餓喔", "我快到了", "等我一下！", "手機快沒電了", "走錯出口了", "往哪邊走？", "在哪裡轉車？", "我的票呢？", "我有鎖門嗎？"], // i18n-ignore
    happy: ["到了！", "好快", "沒遲到！", "剛剛好"], // i18n-ignore
    tired: ["終於到了", "好睏喔", "腳好痠", "等好久", "差點睡著"], // i18n-ignore
    sad: ["好擠喔", "借過一下", "不好意思", "人好多", "你在哪裡？"], // i18n-ignore
    morning: ["還沒睡飽", "想喝咖啡", "早餐吃什麼？"], // i18n-ignore
    evening: ["晚餐吃什麼？", "終於下班了", "快到家了"], // i18n-ignore
  },
  yue: {
    phone: "喂？", greet: ["早晨", "你好", "你好"], line: "{line}喺邊？", // i18n-ignore
    any: ["要遲到喇！", "邊個出口？", "好肚餓呀", "我就到喇", "等埋我！", "電話就嚟冇電", "行錯出口", "行邊邊呀？", "喺邊度轉車？", "有冇鎖門呢？"], // i18n-ignore
    happy: ["到喇！", "好快", "冇遲到！", "啱啱好"], // i18n-ignore
    tired: ["終於到喇", "等咗好耐", "好眼瞓", "對腳好攰", "差啲瞓著"], // i18n-ignore
    sad: ["好逼呀", "唔該借借", "唔好意思", "好多人呀", "你喺邊呀？"], // i18n-ignore
    morning: ["未瞓醒", "想飲咖啡"], // i18n-ignore
    evening: ["今晚食咩？", "放工喇！", "就快到屋企"], // i18n-ignore
  },
  es: {
    greet: ["buenos días", "buenas tardes", "buenas noches"], line: "{line}, ¿por dónde?", // i18n-ignore
    any: ["¡hola!", "¡se me hace tarde!", "¿por dónde se sale?", "qué hambre", "¡ya voy!", "¡ya casi llego!", "casi sin batería", "no era esta salida", "¿qué hora es?", "¡nos vemos!"], // i18n-ignore
    happy: ["¡llegamos!", "¡qué rápido!", "justo a tiempo", "¡qué suerte!"], // i18n-ignore
    tired: ["por fin", "ya era hora", "qué sueño", "casi me duermo", "qué cansancio"], // i18n-ignore
    sad: ["cuánta gente", "¡perdón!", "disculpe", "¿dónde estás?", "qué calor"], // i18n-ignore
    morning: ["necesito un café", "cinco minutos más…"], // i18n-ignore
    evening: ["¿qué hay de cenar?", "qué día tan largo", "ya casi en casa"], // i18n-ignore
  },
  pt: {
    greet: ["bom dia", "boa tarde", "boa noite"], line: "{line}, é por onde?", // i18n-ignore
    any: ["olá!", "que horas são?", "qual é a saída?", "que fome", "já vou!", "espera aí!", "quase sem bateria", "saída errada…", "tranquei a porta?", "até logo!"], // i18n-ignore
    happy: ["chegamos!", "já?", "que rápido!", "que sorte!"], // i18n-ignore
    tired: ["finalmente", "que sono", "que cansaço", "demorou…"], // i18n-ignore
    sad: ["quanta gente", "com licença", "desculpe!", "que calor", "que confusão"], // i18n-ignore
    morning: ["preciso de um café", "só mais cinco minutos…"], // i18n-ignore
    evening: ["vamos jantar?", "que dia longo", "quase em casa"], // i18n-ignore
  },
  fr: {
    phone: "allô ?", greet: ["bonjour", "bonjour", "bonsoir"], line: "{line}, c'est par où ?", // i18n-ignore
    any: ["salut !", "je suis en retard !", "c'est quelle sortie ?", "j'ai faim", "j'arrive !", "attends-moi !", "il est où, mon ticket ?", "mince, mauvaise sortie", "j'ai plus de batterie", "j'ai fermé la porte ?"], // i18n-ignore
    happy: ["on y est !", "déjà ?", "pile à l'heure", "ouf, à temps !"], // i18n-ignore
    tired: ["enfin", "c'était long", "pas trop tôt", "j'ai sommeil", "j'ai mal aux pieds"], // i18n-ignore
    sad: ["quel monde", "pardon !", "excusez-moi", "aïe, mon pied", "t'es où ?"], // i18n-ignore
    morning: ["il me faut un café", "encore cinq minutes…"], // i18n-ignore
    evening: ["on mange quoi ce soir ?", "longue journée", "bonne soirée !"], // i18n-ignore
  },
  de: {
    phone: "hallo?", greet: ["guten Morgen", "guten Tag", "guten Abend"], line: "{line}, wo lang?", // i18n-ignore
    any: ["hallo!", "ich komm zu spät!", "welcher Ausgang?", "hab ich Hunger", "bin gleich da!", "warte auf mich!", "wo ist mein Ticket?", "falscher Ausgang…", "Akku fast leer", "ist der Herd aus?"], // i18n-ignore
    happy: ["da sind wir!", "schon da?", "pünktlich!", "geschafft!", "das ging schnell"], // i18n-ignore
    tired: ["na endlich", "das hat gedauert", "bin so müde", "fast eingeschlafen", "meine Füße…"], // i18n-ignore
    sad: ["so voll hier", "'tschuldigung", "darf ich mal durch?", "aua, mein Fuß", "wo bist du?"], // i18n-ignore
    morning: ["erst mal Kaffee", "noch fünf Minuten…", "viel zu früh"], // i18n-ignore
    evening: ["was gibt's zu essen?", "Feierabend!", "langer Tag", "gleich zu Hause"], // i18n-ignore
  },
  it: {
    phone: "pronto?", greet: ["buongiorno", "salve", "buonasera"], line: "{line}, da che parte?", // i18n-ignore
    any: ["ciao!", "sono in ritardo!", "qual è l'uscita?", "che fame", "arrivo!", "aspettami!", "dov'è il biglietto?", "uscita sbagliata…", "ho il telefono scarico", "ho chiuso la porta?"], // i18n-ignore
    happy: ["eccoci!", "di già?", "appena in tempo!", "in orario!"], // i18n-ignore
    tired: ["finalmente", "era ora", "che sonno", "non arrivava più", "che stanchezza"], // i18n-ignore
    sad: ["che folla", "permesso!", "scusi!", "ahi, il piede", "dove sei?"], // i18n-ignore
    morning: ["mi serve un caffè", "altri cinque minuti…"], // i18n-ignore
    evening: ["cosa si mangia stasera?", "che giornata", "quasi a casa"], // i18n-ignore
  },
  nl: {
    phone: "hallo?", greet: ["goedemorgen", "goedemiddag", "goedenavond"], line: "waar is {line}?", // i18n-ignore
    any: ["hoi!", "ik kom te laat!", "welke uitgang?", "ik heb honger", "ik ben er bijna!", "wacht op mij!", "waar is mijn pasje?", "verkeerde uitgang…", "telefoon bijna leeg", "is de deur wel op slot?"], // i18n-ignore
    happy: ["we zijn er!", "nu al?", "mooi op tijd!", "gehaald!"], // i18n-ignore
    tired: ["eindelijk", "dat duurde lang", "zo moe", "bijna in slaap gevallen", "mijn voeten…"], // i18n-ignore
    sad: ["wat druk", "sorry!", "mag ik er even langs?", "au, mijn voet", "waar ben je?"], // i18n-ignore
    morning: ["eerst koffie", "nog vijf minuutjes…", "veel te vroeg"], // i18n-ignore
    evening: ["wat eten we?", "lange dag", "bijna thuis", "fijne avond!"], // i18n-ignore
  },
  pl: {
    phone: "halo?", greet: ["dzień dobry", "dzień dobry", "dobry wieczór"], line: "gdzie jest {line}?", // i18n-ignore
    any: ["cześć!", "spóźnię się!", "które wyjście?", "burczy mi w brzuchu", "już idę!", "czekaj na mnie!", "gdzie mój bilet?", "nie to wyjście…", "bateria mi pada", "zamknąłem drzwi?"], // i18n-ignore
    happy: ["jesteśmy!", "już?", "zdążyłem!", "szybko poszło", "punktualnie!"], // i18n-ignore
    tired: ["nareszcie", "długo to trwało", "spać mi się chce", "prawie zasnąłem", "nogi mnie bolą"], // i18n-ignore
    sad: ["ale tłok", "przepraszam!", "ale duszno", "au, moja noga", "gdzie jesteś?"], // i18n-ignore
    morning: ["najpierw kawa", "jeszcze pięć minut…"], // i18n-ignore
    evening: ["co na kolację?", "długi dzień", "prawie w domu"], // i18n-ignore
  },
  ru: {
    phone: "алло?", greet: ["доброе утро", "добрый день", "добрый вечер"], line: "где {line}?", // i18n-ignore
    any: ["привет!", "опаздываю!", "где выход?", "есть хочу", "уже иду!", "подожди меня!", "где мой билет?", "не тот выход…", "телефон садится", "я дверь закрыл?"], // i18n-ignore
    happy: ["приехали!", "уже?", "успели!", "быстро доехали", "вовремя!"], // i18n-ignore
    tired: ["наконец-то", "долго ехали", "спать хочу", "чуть не уснул", "ноги гудят"], // i18n-ignore
    sad: ["ну и толпа", "извините!", "разрешите пройти", "ты где?"], // i18n-ignore
    morning: ["сначала кофе", "ещё пять минут…", "не выспался"], // i18n-ignore
    evening: ["что на ужин?", "длинный день", "почти дома"], // i18n-ignore
  },
  tr: {
    phone: "alo?", greet: ["günaydın", "iyi günler", "iyi akşamlar"], line: "{line} nerede?", // i18n-ignore
    any: ["merhaba!", "geç kaldım!", "hangi çıkış?", "çok acıktım", "geliyorum!", "beni bekle!", "kartım nerede?", "yanlış çıkış…", "şarjım bitiyor", "kapıyı kilitledim mi?"], // i18n-ignore
    happy: ["geldik!", "ne çabuk", "yetiştim!", "tam zamanında"], // i18n-ignore
    tired: ["sonunda", "çok uykum var", "uyuyakalmışım", "ayaklarım ağrıdı", "çok bekledim"], // i18n-ignore
    sad: ["çok kalabalık", "pardon!", "müsaade eder misiniz?", "ay, ayağım!", "neredesin?"], // i18n-ignore
    morning: ["önce bir çay", "beş dakika daha…", "uykumu alamadım"], // i18n-ignore
    evening: ["akşama ne yesek?", "uzun bir gündü", "eve az kaldı"], // i18n-ignore
  },
  ar: {
    phone: "ألو؟", greet: ["صباح الخير", "مرحبا", "مساء الخير"], // i18n-ignore
    any: ["السلام عليكم", "تأخرت!", "أين المخرج؟", "جوعان", "أنا في الطريق", "انتظرني!", "أين تذكرتي؟", "لحظة!", "يلا!", "كم الساعة؟", "مع السلامة"], // i18n-ignore
    happy: ["وصلنا!", "الحمد لله", "في الوقت المناسب"], // i18n-ignore
    tired: ["أخيرًا", "تعبت", "انتظرت كثير", "نعسان"], // i18n-ignore
    sad: ["زحمة", "عفوًا", "لو سمحت", "أين أنت؟"], // i18n-ignore
    morning: ["أحتاج قهوة"], // i18n-ignore
    evening: ["يوم طويل"], // i18n-ignore
  },
  id: {
    phone: "halo?", greet: ["selamat pagi", "halo", "selamat malam"], line: "{line} di mana?", // i18n-ignore
    any: ["hai!", "aduh, telat!", "keluar lewat mana?", "laper banget", "otw!", "tungguin dong!", "tiketku mana?", "eh, salah pintu", "baterai tinggal 2%", "pintu udah dikunci?"], // i18n-ignore
    happy: ["sampai!", "cepat ya", "untung keburu!", "tepat waktu"], // i18n-ignore
    tired: ["akhirnya", "lama banget", "ngantuk…", "ketiduran…", "pegal banget"], // i18n-ignore
    sad: ["penuh banget", "permisi!", "maaf, maaf", "aduh, kakiku", "kamu di mana?"], // i18n-ignore
    morning: ["butuh kopi", "lima menit lagi…", "belum sarapan"], // i18n-ignore
    evening: ["makan apa malam ini?", "capek juga hari ini", "bentar lagi sampai rumah"], // i18n-ignore
  },
  th: {
    phone: "ฮัลโหล?", greet: ["สวัสดี", "สวัสดี", "สวัสดี"], line: "{line} อยู่ไหน?", // i18n-ignore
    any: ["สายแล้ว!", "ออกทางไหน?", "หิวจัง", "ใกล้ถึงแล้ว", "รอด้วย!", "บัตรอยู่ไหน?", "ไปทางไหนดี?", "ออกผิดทาง", "แบตจะหมดแล้ว", "ล็อกบ้านยังนะ?", "เปลี่ยนสายตรงไหน?"], // i18n-ignore
    happy: ["ถึงแล้ว!", "เร็วจัง", "ทันพอดี!"], // i18n-ignore
    tired: ["ถึงสักที", "ง่วงจัง", "เมื่อยขา", "รอนานมาก", "เกือบหลับ"], // i18n-ignore
    sad: ["คนเยอะจัง", "ขอทางหน่อย", "ขอโทษที", "แน่นมาก", "อยู่ไหนเนี่ย?"], // i18n-ignore
    morning: ["อยากกินกาแฟ", "ขออีกห้านาที"], // i18n-ignore
    evening: ["เย็นนี้กินอะไรดี?", "เลิกงานแล้ว!", "ใกล้ถึงบ้านแล้ว"], // i18n-ignore
  },
  vi: {
    phone: "a lô?", greet: [null, "xin chào", null], line: "{line} ở đâu?", // i18n-ignore
    any: ["muộn rồi!", "ra cửa nào?", "đói quá", "sắp đến rồi!", "chờ chút!", "vé đâu rồi?", "nhầm cửa rồi", "sắp hết pin", "khóa cửa chưa nhỉ?", "đi thôi!"], // i18n-ignore
    happy: ["đến rồi!", "nhanh quá", "kịp rồi!", "đúng giờ!"], // i18n-ignore
    tired: ["mãi mới đến", "lâu quá", "buồn ngủ quá", "mệt quá", "mỏi chân quá"], // i18n-ignore
    sad: ["đông quá", "xin lỗi", "cho qua chút", "chật quá", "đang ở đâu đấy?"], // i18n-ignore
    morning: ["thèm cà phê", "ngủ thêm năm phút…", "chưa ăn sáng"], // i18n-ignore
    evening: ["tối nay ăn gì?", "tan làm rồi!", "sắp về đến nhà"], // i18n-ignore
  },
};

/** The phone word by country, for the languages where it differs; a country not here has none. */
const PHONE_IN: Record<string, string> = {
  ES: "¿diga?", MX: "¿bueno?", AR: "¿hola?", UY: "¿hola?", CO: "¿aló?", PE: "¿aló?", CL: "¿aló?", VE: "¿aló?", EC: "¿aló?", // i18n-ignore
  BR: "alô?", PT: "estou?", // i18n-ignore
};

/** Each language's countries. */
const SPOKEN_IN: Record<string, string> = {
  en: "US CA GB IE AU NZ SG", ja: "JP", ko: "KR", "zh-Hans": "CN", "zh-TW": "TW", yue: "HK MO",
  es: "ES MX AR CL CO PE UY EC BO PY VE CR PA GT CU DO", pt: "BR PT", fr: "FR", de: "DE AT", it: "IT",
  nl: "NL", pl: "PL", ru: "RU", tr: "TR", ar: "SA AE QA KW BH OM JO LB SY IQ EG LY TN DZ MA YE",
  id: "ID", th: "TH", vi: "VN",
};
const SPOKEN = new Map(Object.entries(SPOKEN_IN).flatMap(([lang, at]) => at.split(" ").map((c) => [c, lang] as const)));

/** How many of the last phrases said anywhere on the map are not said again yet. */
const RECENT = 8;
const recent: string[] = [];

/** What a rider of `mood` might say at a station of `country` at local hour `hour`, `lines` the
 * names they could ask the way to; null for nothing. Every phrase that fits has an equal chance,
 * the phone, the greeting and the way to a line one each. */
export function phraseFor(country: string | null, mood: Mood, hour: number, lines: readonly string[], rand: () => number): string | null {
  const lang = country ? SPOKEN.get(country) : undefined;
  if (!country || !lang) return null;
  const p = PHRASES[lang];
  const pick = <T>(a: readonly T[]) => a[Math.floor(rand() * a.length)];
  const part = hour < 5 ? null : hour < 12 ? 0 : hour < 18 ? 1 : 2;
  const fits = [
    ...p.any, ...p[mood], ...(part === 0 ? p.morning : part === 2 ? p.evening : []),
    mood === "sad" ? null : PHONE_IN[country] ?? p.phone,
    mood === "happy" && part !== null ? p.greet?.[part] : null,
    lines.length ? p.line : null,
  ].filter((s): s is string => !!s && !recent.includes(s));
  if (!fits.length) return null;
  const phrase = pick(fits);
  recent.push(phrase);
  if (recent.length > RECENT) recent.shift();
  // the name keeps its own text direction inside the sentence
  const said = phrase.replace("{line}", () => `\u2068${pick(lines)}\u2069`);
  // Arabic reads right to left on a canvas drawn left to right
  return lang === "ar" ? `\u2067${said}\u2069` : said;
}
