"""A fresh session is random; canonical values are stable inside the session."""
import ipaddress
import random
import re
from functools import lru_cache
from .schema import validate_spans
from .rules import digits, inn_complete, valid_inn, valid_card, valid_ogrnip, EMAIL, BIRTH

MALE = "Александр Алексей Андрей Антон Артём Борис Вадим Валентин Василий Виктор Владимир Владислав Геннадий Георгий Григорий Даниил Денис Дмитрий Евгений Иван Игорь Илья Кирилл Константин Леонид Максим Михаил Никита Николай Олег Павел Пётр Роман Руслан Сергей Станислав Степан Тимофей Фёдор Юрий Ярослав".split()
FEMALE = "Александра Алина Алла Анастасия Анна Валентина Валерия Вера Вероника Виктория Галина Дарья Диана Евгения Екатерина Елена Елизавета Ирина Ксения Лариса Лидия Людмила Любовь Маргарита Марина Мария Надежда Наталья Нина Оксана Ольга Полина Светлана София Тамара Татьяна Ульяна Юлия Яна".split()
SURNAMES = "Алексеев Андреев Антонов Белов Беляев Борисов Васильев Виноградов Волков Воробьёв Гаврилов Григорьев Данилов Дмитриев Егоров Жуков Зайцев Иванов Игнатьев Козлов Комаров Крылов Кузнецов Лебедев Макаров Михайлов Морозов Никитин Николаев Новиков Орлов Павлов Петров Попов Романов Семёнов Сергеев Сидоров Смирнов Соколов Соловьёв Степанов Тарасов Титов Фёдоров Филиппов Фомин Чернов Шестаков Щербаков Яковлев".split()


@lru_cache(maxsize=1)
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=3)
def replacement_pool(kind):
    from faker.providers.person.ru_RU import Provider
    raw=(SURNAMES+list(Provider.last_names_male)) if kind=="surname" else ((FEMALE+list(Provider.first_names_female)) if kind=="femn" else (MALE+list(Provider.first_names_male)))
    wanted="Surn" if kind=="surname" else "Name"
    values = set()
    for value in raw:
        parses = [p for p in morph().parse(value) if p.is_known and wanted in p.tag
                  and p.tag.case=="nomn" and p.tag.number=="sing"
                  and p.normal_form==value.lower() and (kind=="surname" or p.tag.gender==kind)]
        for p in parses:
            genders = ("masc", "femn") if kind=="surname" else (kind,)
            forms = [p.inflect({case, "sing", gender})
                     for gender in genders for case in ("nomn", "gent", "datv", "accs", "ablt", "loct")]
            forms += [p.inflect({case, "plur"}) for case in ("nomn", "gent", "datv", "accs", "ablt", "loct")]
            if all(form is not None for form in forms):
                values.add(value)
                break
    return sorted(values)


def restore_format(original, replacement_digits):
    it = iter(replacement_digits)
    value = "".join(next(it) if c in "0123456789" else c for c in original)
    if next(it,None) is not None: raise ValueError("Digit count mismatch")
    return value


def restore_case(original,replacement):
    if original.isupper(): return replacement.upper()
    if original.islower(): return replacement.lower()
    if original.istitle(): return replacement.title()
    return replacement


def analyse_person(value,label,context="",before=""):
    wanted = "Name" if label=="NAME" else "Surn"
    parses = [p for p in morph().parse(value) if wanted in p.tag]
    if not parses: parses = morph().parse(value)
    # Resolve Женя/Саша and ambiguous surnames from nearby pronouns, verbs,
    # adjectives or a neighbouring unambiguous name. No gold annotations used.
    words = re.findall(r"[А-Яа-яЁё]+",context)
    evidence = []
    for w in words:
        if w.casefold()==value.casefold(): continue
        if w.lower() in ("она","её","ее"): evidence.append("femn"); continue
        if w.lower() in ("он","его"): evidence.append("masc"); continue
        ps = morph().parse(w)
        p = ps[0]
        if p.tag.gender in ("masc","femn") and ("past" in p.tag or p.tag.POS in ("ADJF","PRTF") or "Name" in p.tag):
            evidence.append(p.tag.gender)
    known_genders={p.tag.gender for p in parses if p.tag.gender in ("masc","femn")}
    gender = next(iter(known_genders)) if len(known_genders)==1 else (max(sorted(set(evidence)),key=evidence.count) if evidence else None)
    hint_match = re.search(r"(?:^|\s)(к|ко|о|об|обо|для|от|у|без|до|из|с|со)\s*$",before.lower())
    case = {"к":"datv","ко":"datv","о":"loct","об":"loct","обо":"loct","для":"gent","от":"gent","у":"gent","без":"gent","до":"gent","из":"gent","с":"ablt","со":"ablt"}.get(hint_match.group(1)) if hint_match else None
    filtered = [p for p in parses if (not gender or p.tag.gender==gender) and (not case or p.tag.case==case)]
    if not filtered: filtered = [p for p in parses if not case or p.tag.case==case]
    p = max(filtered or parses,key=lambda p:p.score)
    gender = gender or p.tag.gender
    if gender not in ("masc", "femn"):
        gender = "masc"
    return p, gender, case or p.tag.case or "nomn", p.tag.number or "sing"


class AnonymizationSession:
    def __init__(self, seed=None):
        self.rng = random.SystemRandom() if seed is None else random.Random(seed)
        self.cache = {}
        self.used = {}

    def _random_digits(self,n):
        return "".join(self.rng.choice("0123456789") for _ in range(n))

    def _remember(self,key,make):
        if key not in self.cache:
            for _ in range(1000):
                value = make()
                if (key[0],value) not in self.used:
                    self.cache[key]=value; self.used[(key[0],value)]=key; break
            else: raise RuntimeError("Unable to generate a distinct replacement")
        return self.cache[key]

    def person(self,value,label,context,before):
        if "-" in value or "‑" in value:
            sep = "‑" if "‑" in value else "-"
            return sep.join(self.person(part,label,context,before) for part in value.split(sep))
        p,gender,case,number = analyse_person(value,label,context,before)
        canonical = p.normal_form
        if label=="SURNAME":
            male = p.inflect({"masc","sing","nomn"})
            if male: canonical=male.word
        key = (label,canonical.replace("ё","е"),gender if label=="NAME" else "family")
        pool = replacement_pool("surname" if label=="SURNAME" else ("femn" if gender=="femn" else "masc"))
        def make():
            candidates = [x for x in pool if x.lower().replace("ё","е") != canonical.replace("ё","е")]
            return self.rng.choice(candidates)
        base = self._remember(key,make)
        candidates = [x for x in morph().parse(base) if ("Surn" if label=="SURNAME" else "Name") in x.tag]
        if label=="NAME":
            agreeing=[p for p in candidates if p.tag.gender==gender or "ms-f" in p.tag]
            if agreeing:candidates=agreeing
        selected = max(candidates,key=lambda p:(p.tag.case=="nomn",p.tag.number=="sing",p.score)) if candidates else morph().parse(base)[0]
        grammemes = {case,number}
        if number!="plur" and (label=="SURNAME" or "ms-f" in selected.tag): grammemes.add(gender)
        form = selected.inflect(grammemes)
        if form is None: raise ValueError(f"Cannot inflect synthetic person: {value}")
        return restore_case(value,form.word)

    def structured(self,value,label):
        d = digits(value)
        if label=="EMAIL":
            if not EMAIL.fullmatch(value): raise ValueError("Invalid email")
            local,domain = value.rsplit("@",1)
            key=(label,local,domain.lower())
            def make():
                if not any(c.isalnum() for c in local):
                    return "".join(self.rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(8))+local
                return "".join(self.rng.choice("abcdefghijklmnopqrstuvwxyz".replace(c.lower(),"")) if c.isalpha() else self.rng.choice("0123456789".replace(c,"")) if c.isdigit() else c for c in local)
            return self._remember(key,make)+"@"+domain
        if label=="IP":
            ip=ipaddress.ip_address(value)
            key=(label,str(ip))
            def make():
                if ip.version==4:
                    parts=value.split("."); candidate=".".join(parts[:2]+[str(self.rng.randrange(256)),str(self.rng.randrange(1,255))])
                else:
                    candidate=str(ipaddress.IPv6Address((int(ip)>>64<<64)|self.rng.getrandbits(64)))
                return candidate if ipaddress.ip_address(candidate)!=ip else make()
            changed=self._remember(key,make)
            if ip.version==6 and ":" in value and "::" not in value:
                return ipaddress.ip_address(changed).exploded.upper() if value.isupper() else ipaddress.ip_address(changed).exploded
            return changed
        if label=="BIRTH_CERT":
            if not BIRTH.fullmatch(value): raise ValueError("Invalid birth certificate")
            m=re.search(r"\d{6}$",value)
            if not m: raise ValueError("Invalid birth certificate")
            original=m.group();key=(label,re.sub(r"[\s№–-]","",value))
            def make():
                candidate=self._random_digits(6)
                return candidate if candidate!=original else make()
            return value[:m.start()]+self._remember(key,make)
        key=(label,d)
        def make():
            for _ in range(100000):
                if label=="INN":
                    if not valid_inn(value): raise ValueError("Invalid INN")
                    count=2 if len(d)==12 else 1
                    candidate=inn_complete(d[:4]+self._random_digits(len(d)-4-count))
                    # Stronger interpretation of the assignment: keep the original
                    # checksum digits too, select a compatible random body.
                    if candidate[-count:]!=d[-count:]: continue
                elif label=="BANK_CARD":
                    if not valid_card(value): raise ValueError("Invalid card")
                    candidate=d[:6]+self._random_digits(len(d)-10)+d[-4:]
                    if not valid_card(candidate): continue
                elif label=="PASSPORT":
                    if len(d)!=10: raise ValueError("Invalid passport")
                    candidate=d[:4]+self._random_digits(6)
                elif label=="OGRNIP":
                    if not valid_ogrnip(d): raise ValueError("Invalid OGRNIP")
                    base=d[:5]+self._random_digits(9)
                    candidate=base+str(int(base)%13%10)
                    if candidate[-1]!=d[-1]: continue
                elif label=="KLADR":
                    if len(d) not in (13,17,19): raise ValueError("Unsupported KLADR length")
                    # Keep region/district. At locality/street level keep actuality.
                    tail=2 if len(d) in (13,17) else 0
                    candidate=d[:5]+self._random_digits(len(d)-5-tail)+(d[-tail:] if tail else "")
                else: raise ValueError(f"Unknown structured label {label}")
                if candidate!=d: return candidate
            raise RuntimeError("Replacement constraints cannot be satisfied")
        return restore_format(value,self._remember(key,make))

    def anonymize(self,text,spans):
        spans=validate_spans(text,spans)
        replacements=[]
        for s in spans:
            value=text[s.start:s.end]
            # Sentence-local evidence avoids borrowing gender from another person.
            left=max(text.rfind(".",0,s.start),text.rfind("!",0,s.start),text.rfind("\n",0,s.start))+1
            endings=[x for x in (text.find(".",s.end),text.find("!",s.end),text.find("\n",s.end)) if x>=0]
            right=min(endings) if endings else len(text)
            context=text[max(left,s.start-45):min(right,s.end+45)]
            replacement=self.person(value,s.label,context,text[max(left,s.start-20):s.start]) if s.label in ("NAME","SURNAME") else self.structured(value,s.label)
            replacements.append({"label":s.label,"start":s.start,"end":s.end,"original":value,"replacement":replacement})
        result=text
        for r in reversed(replacements):
            result=result[:r["start"]]+r["replacement"]+result[r["end"]:]
        return result,replacements


def mask(text,spans):
    result=text
    for s in reversed(validate_spans(text,spans)):
        result=result[:s.start]+"*"*(s.end-s.start)+result[s.end:]
    return result


def anon(text,detector,seed=None):
    spans=detector(text)
    result,_=AnonymizationSession(seed).anonymize(text,spans)
    return result,[s.triple() for s in spans]
