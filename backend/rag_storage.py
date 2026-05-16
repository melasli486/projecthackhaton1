import os
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


load_dotenv()

class LawRAGEngine:
    def __init__(
        self,
        db_path="backend/chroma_db",
        kanun_klasoru="backend/kanunlar"
    ):
        self.db_path = db_path
        self.kanun_klasoru = kanun_klasoru
        self.embeddings = self._embedding_hazirla()
        self.vector_store = self._veritabani_hazirla()

    def _embedding_hazirla(self):
        try:
            print("🔄 Yerel embedding aranıyor...")
            yerel = OpenAIEmbeddings(
                model="bge-m3",
                api_key="yerel-anahtar",
                base_url="http://localhost:11434/v1"
            )
            yerel.embed_query("test")
            print("✅ Yerel embedding aktif.")
            return yerel
        except Exception:
            print("⚠️HuggingFace embedding devrede .")
            # DÜZELTME: Sürüm uyuşmazlıklarını önleyen en kararlı evrensel model ismi atandı.
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )

    def _pdf_yukle(self):
        """Kanunlar klasöründeki tüm PDF'leri okur ve chunk'lara böler."""
        tum_parcalar = []

        if not os.path.exists(self.kanun_klasoru):
            print(f"⚠️ '{self.kanun_klasoru}' klasörü bulunamadı!")
            return tum_parcalar

        pdf_dosyalari = [
            f for f in os.listdir(self.kanun_klasoru)
            if f.endswith(".pdf")
        ]

        if not pdf_dosyalari:
            print("⚠️ Kanunlar klasöründe PDF bulunamadı!")
            return tum_parcalar

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,       # Her parça 500 karakter
            chunk_overlap=100,    # Parçalar arası 100 karakter örtüşme
            separators=["\n\n", "\n", ".", " "]
        )

        for pdf_dosya in pdf_dosyalari:
            tam_yol = os.path.join(self.kanun_klasoru, pdf_dosya)
            print(f"📄 Yükleniyor: {pdf_dosya}")
            try:
                loader = PyPDFLoader(tam_yol)
                sayfalar = loader.load()

                # Her chunk'a hangi PDF'den geldiğini etiketle
                for sayfa in sayfalar:
                    sayfa.metadata["kaynak"] = pdf_dosya

                parcalar = splitter.split_documents(sayfalar)
                tum_parcalar.extend(parcalar)
                print(f"   ✅ {len(parcalar)} parça oluşturuldu.")
            except Exception as e:
                print(f"   ❌ Hata: {pdf_dosya} → {e}")

        print(f"\n📚 Toplam {len(tum_parcalar)} kanun parçası yüklendi.")
        return tum_parcalar

    def _veritabani_hazirla(self):
        """ChromaDB'yi hazırlar. PDF varsa yükler, yoksa uyarır."""
        os.makedirs(self.db_path, exist_ok=True)

        # Daha önce oluşturulmuşsa direkt yükle
        if os.path.exists(
            os.path.join(self.db_path, "chroma.sqlite3")
        ):
            print(f"💾 ChromaDB diskten yükleniyor: {self.db_path}")
            return Chroma(
                persist_directory=self.db_path,
                embedding_function=self.embeddings
            )

        # İlk kez: PDF'leri oku ve ChromaDB'ye göm
        print("✨ İlk kurulum: PDF'ler okunuyor...")
        parcalar = self._pdf_yukle()

        if not parcalar:
            print("⚠️ PDF yüklenemedi, boş DB oluşturuluyor.")
            return Chroma(
                persist_directory=self.db_path,
                embedding_function=self.embeddings
            )

        print("⚙️ ChromaDB'ye gömülüyor, biraz bekleyin...")
        db = Chroma.from_documents(
            documents=parcalar,
            embedding=self.embeddings,
            persist_directory=self.db_path
        )
        print("✅ Tüm kanunlar ChromaDB'ye kaydedildi!")
        return db

    def yeni_pdf_ekle(self, pdf_yolu: str):
        """Sonradan yeni bir kanun PDF'i eklemek için."""
        print(f"➕ Yeni PDF ekleniyor: {pdf_yolu}")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        loader = PyPDFLoader(pdf_yolu)
        sayfalar = loader.load()
        parcalar = splitter.split_documents(sayfalar)
        self.vector_store.add_documents(parcalar)
        print(f"✅ {len(parcalar)} yeni parça eklendi.")

    def mevzuat_ara(self, ihbar_metni: str, k: int = 3) -> str:
        """İhbara en uygun kanun maddelerini bulur."""
        if not self.vector_store:
            return "⚠️ Mevzuat veri tabanına ulaşılamadı."
        arama_metni = ihbar_metni.strip() if ihbar_metni else ""
        if len(arama_metni) < 5:
            arama_metni = "moloz dökümü hafriyat atığı çevre kirliliği cezası"

        sonuclar = self.vector_store.similarity_search(
            ihbar_metni, k=k
        )

        if not sonuclar:
            return "İlgili yasal dayanak bulunamadı."

        # Bulunan maddeleri birleştir
        cikti = []
        for i, doc in enumerate(sonuclar, 1):
            kaynak = doc.metadata.get("kaynak", "Bilinmiyor")
            cikti.append(
                f"[{i}. Kaynak: {kaynak}]\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(cikti)

    def kanun_ara(self, ihbar_metni: str) -> str:
        return self.mevzuat_ara(ihbar_metni)

# graph_manager.py için köprü
RAGManager = LawRAGEngine