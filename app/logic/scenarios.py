"""Sahnalashtirilgan yozuvlar ssenariylari (T3.6): o'qitish va sinov uchun namunalar.

Har ssenariy hodisa sinfiga bog'langan; maqsad har sinfga kamida 200 ta namuna.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    group: str  # "qo'l" | "stol" | "sessiya"
    label: str  # o'qitishdagi sinf
    hint: str
    target: int = 200


SCENARIOS: list[Scenario] = [
    Scenario("money_single", "Pul berish: bir dona", "qo'l", "pul_berish",
             "Mijoz kassirga bitta kupyura uzatadi (va aksincha)"),
    Scenario("money_stack", "Pul berish: dasta", "qo'l", "pul_berish",
             "Bir nechta kupyura dasta holida"),
    Scenario("money_folded", "Pul berish: buklangan", "qo'l", "pul_berish",
             "Buklangan yoki kaftda yashirilgan pul"),
    Scenario("handshake", "Qo'l berib so'rashish", "qo'l", "qol_berish",
             "Stol ustidan qo'l berib ko'rishish, hech narsa uzatilmaydi"),
    Scenario("document", "Hujjat berish", "qo'l", "boshqa_buyum",
             "Pasport, chek, qog'oz uzatish"),
    Scenario("phone", "Telefon berish", "qo'l", "boshqa_buyum",
             "Telefonni ko'rsatish yoki uzatish"),
    Scenario("near_no_contact", "Yaqin turish (kontaktsiz)", "qo'l", "hodisa_emas",
             "Qo'llar yaqin, lekin hech narsa uzatilmaydi (soxta signal uchun)"),
    Scenario("desk_take", "Mijoz stoldan oladi", "stol", "stoldan_olish",
             "Mijoz stol ustidagi buyumni oladi (kassir harakati yozilmaydi)"),
    Scenario("desk_put", "Mijoz stolga qo'yadi", "stol", "stolga_qoyish",
             "Mijoz buyumni stolga qo'yib qo'lini tortadi"),
    Scenario("desk_cross", "Kassir tomonidan olish", "stol", "kassir_tomoni",
             "Mijoz qo'li stolning kassir tomoniga o'tadi"),
    Scenario("enter_together", "Birga kirish", "sessiya", "birga_kirish",
             "Ikki-uch odam birga kirib, keyin ajraladi", target=50),
    Scenario("similar_clothes", "O'xshash kiyim", "sessiya", "oxshash_kiyim",
             "Bir xil rangdagi kiyimdagi odamlar navbat bilan kiradi", target=50),
    Scenario("short_exit", "Qisqa chiqib qaytish", "sessiya", "qaytish",
             "Chiqib 1 daqiqa ichida qaytib kirish", target=50),
]  # fmt: skip
BY_ID = {s.id: s for s in SCENARIOS}
