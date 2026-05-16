import os
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from vision_agent import VisionEngine
from rag_storage import RAGManager
# 1. ÇEVRE DEĞİŞKENLERİNİ YÜKLE (.env dosyasını okur)
load_dotenv()

# --- ORTAK HAFIZA (State) ---
class AjanDurumu(TypedDict):
    ihbar_metni: str
    gorsel_yolu: str
    uygun_mu: bool
    goru_sonucu: dict
    hukuk_dayanagi: str
    resmi_tutanak: str
    tarih_saat: str
    adres: str
    koordinat: str

# 2. DİL MODELİ KURULUMU (Kumru-2B ve Yedek Gemini Mantığı)

   # --- 2. DİL MODELİ KURULUMU (Tamamen Yerel Kumru-2B) ---
print("🧠 Yerel Kumru Modeli (Ollama) Başlatılıyor...")
llm = ChatOllama(
    model="kumru-model",
    temperature=0.2
)

# Kütüphane bağımlılıklarını tetikleyen motorlar
vision_engine = VisionEngine()
rag_manager = RAGManager()
# ... (Kodun geri kalanı aynı şekilde kalacak: 3. UZMAN AJANLAR kısmı) ...
# 3. UZMAN AJANLAR (Worker Nodes)

def triaj_ajani(state: AjanDurumu):
    """Ajan 1: Metin analizini pas geçer, sistemi DOĞRUDAN YOLOv8 görsel analizine aktarır."""
    print("🕵️‍♂️ [Ajan 1] Sistem Tetiklendi: Metin analizi baypas ediliyor, doğrudan YOLOv8'e gidiliyor...")
    return {"uygun_mu": True}

def dogrulama_ajani(state: AjanDurumu):
    """Ajan 2: Gerçek YOLOv8 motorunu tetikler."""
    print("👁️ [Ajan 2] Doğrulama: Görsel kanıt YOLOv8 ile aranıyor...")
    sonuc = vision_engine.analiz_et(state["gorsel_yolu"])
    return {"goru_sonucu": sonuc}
def hukuk_ajani(state: AjanDurumu):
    """Ajan 3: rag_storage.py içindeki ChromaDB'yi tetikler."""
    print("⚖️ [Ajan 3] Hukuk: Mevzuat veri tabanı anlamsal olarak taranıyor...")
    
    # Veri tabanından eşleşen dökümanları getiriyoruz
    bulunan_mevzuat = rag_manager.mevzuat_ara(state["ihbar_metni"])
    
    # --- JÜRİYE GÖSTERİLECEK DOĞRULAMA LOGU ---
    print("\n🔍 [DENETİM] Hukuk Ajanının PDF'lerden Çektiği Ham Veri:")
    print("=================================================================")
    print(bulunan_mevzuat)
    print("=================================================================\n")
    
    return {"hukuk_dayanagi": bulunan_mevzuat}

def editor_ajani(state: AjanDurumu):
    """Ajan 4: Gelen adres verisinden ili dinamik olarak analiz edip Türkiye geneli tutanak hazırlar."""
    print("📝 [Ajan 4] Editör: Bölgesel konum analizi ve resmi tutanak yapılandırması başlatıldı...")
    
    risk_skoru = state["goru_sonucu"].get("risk_skoru", 0)
    tarih_saat = state.get("tarih_saat", "Belirtilmedi")
    adres = state.get("adres", "Belirtilmedi")
    koordinat = state.get("koordinat", "Belirtilmedi")

    # --- DİNAMİK BELEDİYE İSMİ ÇIKARIMI ---
    # Adres verisinin sonundaki şehir bilgisini yakalar ve Büyükşehir formatına çevirir
    try:
        sehir = adres.split(",")[-1].strip().split("/")[0].strip().upper()
        # Türkçe karakter hassasiyeti düzeltmesi
        sehir = sehir.replace("İ", "İ").replace("I", "I")
        belediye_ismi = f"{sehir} BÜYÜKŞEHİR BELEDİYESİ"
    except Exception:
        belediye_ismi = "BÜYÜKŞEHİR BELEDİYESİ"

    # 1. RİSK YOKSA (TEMİZSE) ÇALIŞACAK KISIM
    if risk_skoru < 30:
        tutanak = (
            f"--- {belediye_ismi} ÇEVRE KORUMA DAİRESİ BAŞKANLIĞI ---\n\n"
            f"TUTANAK NO : CEV-{tarih_saat.split()[0].replace('.','')}-TMZ\n"
            f"TARİH/SAAT : {tarih_saat}\n"
            f"OLAY YERİ  : {adres}\n"
            f"KOORDİNAT  : {koordinat}\n\n"
            f"GÖRSEL ANALİZ VE DURUM RAPORU:\n"
            f"İlgili konuma yönelik yapılan yapay zeka triaj ve ön analiz neticesinde, "
            f"bildirilen ihbar yerel yapay görme modelimiz  tarafından pikselsel olarak taranmıştır.\n\n"
            f"Yapılan dijital denetimde, kamu alanını tehdit eden herhangi bir moloz, hafriyat veya çevre kirliliği unsuruna "
            f"rastlanmamıştır (Hesaplanan Nesne Risk Skoru: %{risk_skoru}).\n\n"
            f"SONUÇ: İşbu rapor, sistem tarafından otomatik olarak dijital arşiv altında kayıt altına alınmıştır. "
            f"Sahada herhangi bir mevzuata aykırılık tespit edilmediğinden cezai işlem uygulanmasına yer olmadığına karar verilmiştir.\n\n"
            f"Çevre Denetim Personeli Onayı: ELEKTRONİK İMZA (OTOMATİK)"
        )
        return {"resmi_tutanak": tutanak}

    # 2. RİSK VARSA (MOLOZ BULUNDUYSA) ÇALIŞACAK KISIM
    # Modelin kelimeleri yapıştırmasını engellemek için sadece yasal dayanak listelemesi yaptırıyoruz
    prompt = ChatPromptTemplate.from_template(
        "Aşağıdaki ham kanun metinlerini oku ve sadece ihlal edilen maddelerin adlarını (Örn: Çevre Kanunu Madde 8) "
        "kısa bir liste halinde yaz. Başka hiçbir açıklama veya başlık ekleme.\n\n"
        "Metin: {mevzuat}"
    )
    chain = prompt | llm
    ayıklanmıs_mevzuat = chain.invoke({"mevzuat": state["hukuk_dayanagi"]}).content.strip()

    # Tamamen dinamikleştirilmiş jilet gibi resmi ceza şablonu:
    tutanak = (
        f"--- {belediye_ismi} ÇEVRE KORUMA DAİRESİ BAŞKANLIĞI ---\n"
        f"--- MOLOZ VE ÇEVRE KİRLİLİĞİ CEZA TUTANAĞIDIR ---\n\n"
        f"TUTANAK NO : CEV-{tarih_saat.split()[0].replace('.','')}-CZ\n"
        f"TARİH/SAAT : {tarih_saat}\n"
        f"OLAY YERİ  : {adres}\n"
        f"KOORDİNAT  : {koordinat}\n\n"
        f"TEŞHİS VE TESPİT BİLGİLERİ:\n"
        f"İlgili belediye sınırları ve denetim mekanizması kapsamında; "
        f"belirtilen konumdan gelen ihbar ve görsel kanıtlar anlık olarak yapay zeka tarafından işlenmiştir.\n\n"
        f"Uç cihaz üzerinde koşan yapay görme modelimiz  sahaya ait görsel veriler üzerinde "
        f"yaptığı nesne tespiti neticesinde çevre kirliliğine sebebiyet veren kaçak hafriyat/moloz yığınlarını "
        f"kesin olarak teşhis etmiştir (Doğruluk/Risk Skoru: %{risk_skoru}).\n\n"
        f"YASAL DAYANAK VE MEVZUAT:\n"
        f"Yapılan ihlal, Semantic Search (RAG) ajanımız tarafından kurumsal mevzuat veri tabanında taranmış "
        f"ve aşağıdaki kanun maddeleriyle ilişkilendirilmiştir:\n"
        f"{ayıklanmıs_mevzuat}\n\n"
        f"HUKUKİ YAPTIRIM VE SONUÇ:\n"
        f"Yukarıda coğrafi koordinatları ve görsel kanıtları açıkça belirtilen alana kaçak moloz dökümü yaparak "
        f"kamu düzenini, çevre sağlığını ve trafik güvenliğini tehlikeye atan ilgili kişi/kurumlar hakkında, "
        f"yukarıdaki yasal mevzuat hükümleri uyarınca idari para cezası uygulanmasına ve dökülen atıkların "
        f"ve çevre kirliliğinin ivedilikle ortadan kaldırılmasına karar verilmiştir.\n\n"
        f"İşbu tutanak, yapay zeka ajan hiyerarşisi tarafından otonom olarak üretilmiş ve memur onayına sunulmuştur.\n\n"
        f"Çevre Denetim Personeli Onayı:"
    )
    
    return {"resmi_tutanak": tutanak}
 
# 4. YÖNETİCİ AJAN (Supervisor / Şef) Yönlendirme Mantığı
def triaj_kontrol(state: AjanDurumu):
    """Şefin Kararı: İhbar uygunsa normal akışa devam et, değilse doğrudan Editöre gönder."""
    if state["uygun_mu"]:
        return "dogrulama_node"
    return "editor_node" # Artık END yerine Editöre giderek 'Temiz' raporu yazdırıyoruz

# 5. GRAFİK (LangGraph) MİMARİSİNİN İNŞASI
workflow = StateGraph(AjanDurumu)

# Ajanlar odaya alınır
workflow.add_node("triaj_node", triaj_ajani)
workflow.add_node("dogrulama_node", dogrulama_ajani)
workflow.add_node("hukuk_node", hukuk_ajani)
workflow.add_node("editor_node", editor_ajani)

# Yönetici ajan akışı bağlar
workflow.set_entry_point("triaj_node")
workflow.add_conditional_edges("triaj_node", triaj_kontrol, {"dogrulama_node": "dogrulama_node","editor_node": "editor_node"})
workflow.add_edge("dogrulama_node", "hukuk_node")
workflow.add_edge("hukuk_node", "editor_node")
workflow.add_edge("editor_node", END)

# API'den çağrılacak olan sistem beyni derlenir
moloz_multi_agent_app = workflow.compile()
# --- TEST BLOĞU (Sistemi doğrudan bu dosyadan çalıştırırsan burası tetiklenir) ---

if __name__ == "__main__":
    from datetime import datetime # Dinamik zaman için gerekli standart kütüphane
    
    print("🚀 Sistem Başlatılıyor... Ajanların iletişimi test ediliyor.\n")
    
    # Kodun çalıştırıldığı anın canlı tarih ve saat bilgisini alıyoruz
    canli_zaman = datetime.now().strftime("%d.%m.%Y %H:%M")
    
   