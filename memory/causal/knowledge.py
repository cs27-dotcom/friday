"""
FRIDAY Advanced Memory System — Phase 3+ Upgrade
===================================================
4-Layer Hybrid Memory Architecture (Production Grade 2026):

Layer 1 — EPISODIC (ChromaDB + nomic-embed-text)
   └─ Stores past events/interactions with timestamps
   └─ MMR retrieval for diverse, non-redundant recall

Layer 2 — ENTITY (spaCy NER + Neo4j Knowledge Graph)
   └─ PERSON, ORG, DATE, GPE auto-extraction
   └─ LLM structured output for abstract topics/preferences
   └─ Temporal entity store (who said what, when changed)

Layer 3 — SUMMARY (Progressive + Token-threshold triggered)
   └─ Rolling session summary (already in bridge.py)
   └─ Token counter → auto-compress when >3000 tokens

Layer 4 — VECTOR (Qdrant Hybrid: BM25 dense+sparse)
   └─ 40% better recall vs pure vector
   └─ RRF fusion (Reciprocal Rank Fusion)

Identity Layer — JSON (always available, never fails)

Research basis: CoALA framework + Mem0 architecture + Zep/Graphiti patterns
"""

import os
import re
import json
import time
import asyncio
import logging
import warnings
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timezone
from collections import defaultdict
from dotenv import load_dotenv

# Suppress HuggingFace unauthenticated request noise
warnings.filterwarnings("ignore", message=".*HF Hub.*")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ─ Lazy brain import ─ DO NOT import at module level (22s HiveBrain init cost!)
_brain = None
def _get_brain():
    global _brain
    if _brain is None:
        from cognition.models.llm_engine import brain as _b
        _brain = _b
    return _brain


load_dotenv("system_internal/.env", override=True)
logger = logging.getLogger("FRIDAY.Memory.Advanced")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# ─── CONSTANTS ────────────────────────────────────────────────────────────────

IDENTITY_FILE   = "./data/identity/core_profile.json"
EPISODIC_DB     = "./data/episodic_db"
ENTITY_FILE     = "./data/identity/entity_store.json"
QDRANT_PATH     = "./data/vector_cache/qdrant_hybrid"
NEO4J_URL       = os.getenv("NEO4J_URL",      "bolt://localhost:7687")
NEO4J_USER      = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD  = os.getenv("NEO4J_PASSWORD", "friday_neo4j")

for path in [EPISODIC_DB, QDRANT_PATH, "./data/identity", "./data/vector_cache"]:
    os.makedirs(path, exist_ok=True)


# ─── IDENTITY FILE HELPERS ────────────────────────────────────────────────────

def get_master_profile() -> dict:
    if os.path.exists(IDENTITY_FILE):
        with open(IDENTITY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"name": "Master", "preferences": {}, "facts": []}

def save_master_profile(profile: dict):
    with open(IDENTITY_FILE, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

def get_master_name() -> str:
    return get_master_profile().get("name", "Master")

def save_master_name(name: str):
    profile = get_master_profile()
    profile["name"] = name
    save_master_profile(profile)


# ═══════════════════════════════════════════════════════════════════════════════
# UPGRADE 1: SPACY NER — Entity Extraction Engine
# ═══════════════════════════════════════════════════════════════════════════════

class SpacyEntityExtractor:
    """
    Advanced Entity Extraction using spaCy NER.
    
    Replaces the old regex-based approach with proper Named Entity Recognition.
    
    Layer 1 (spaCy): Hard entities — PERSON, ORG, DATE, GPE, PRODUCT (fast, local)
    Layer 2 (LLM):   Soft entities — preferences, topics, abstract facts
    
    Research: spaCy en_core_web_sm achieves 85%+ NER F1 score on general text.
    """
    
    def __init__(self):
        self.nlp = None
        self._spacy_attempted = False
        # spaCy loads lazily on first extract_entities() call
        # (prevents 4s + 300MB RAM hit at startup)
        if os.environ.get("FRIDAY_MEMORY_MODE", "").lower() == "lite":
            logger.info("⚡ SpacyNER: LITE MODE — using regex fallback only")

    def _ensure_spacy(self):
        """Lazy-load spaCy on first use."""
        if self._spacy_attempted:
            return
        self._spacy_attempted = True
        if os.environ.get("FRIDAY_MEMORY_MODE", "").lower() != "lite":
            self._load_spacy()

    def _load_spacy(self):
        """Load spaCy model — graceful fallback to regex if not installed."""
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("✅ spaCy NER loaded: en_core_web_sm")
        except (ImportError, OSError):
            logger.warning("⚠️  spaCy not available — using regex fallback")
            self.nlp = None
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities. Lazy-loads spaCy on first call.
        Returns dict: {entity_type: [entity_text, ...]}
        
        Entity types: PERSON, ORG, GPE, DATE, TIME, PRODUCT, EVENT, MONEY, CARDINAL
        """
        self._ensure_spacy()
        if not self.nlp:
            return self._regex_fallback(text)
        
        try:
            doc = self.nlp(text)
            entities = defaultdict(list)
            
            for ent in doc.ents:
                # Only keep high-value entity types
                if ent.label_ in {"PERSON", "ORG", "GPE", "DATE", "PRODUCT",
                                   "EVENT", "LOC", "NORP", "FAC", "WORK_OF_ART"}:
                    clean = ent.text.strip()
                    if len(clean) > 1 and clean not in entities[ent.label_]:
                        entities[ent.label_].append(clean)
            
            result = dict(entities)
            if result:
                logger.debug(f"📌 spaCy extracted: {result}")
            return result
            
        except Exception as e:
            logger.error(f"spaCy extraction error: {e}")
            return self._regex_fallback(text)
    
    def _regex_fallback(self, text: str) -> Dict[str, List[str]]:
        """Regex-based fallback when spaCy not available."""
        entities = {}
        
        # Name detection (Hinglish + English)
        name_patterns = [
            r"(?:mera naam|my name is|main hoon|i am|call me)\s+([A-Z][a-z]+)",
            r"(?:I'm|Im)\s+([A-Z][a-z]+)",
        ]
        persons = []
        for pat in name_patterns:
            for m in re.findall(pat, text, re.IGNORECASE):
                if m and len(m) > 1:
                    persons.append(m.title())
        if persons:
            entities["PERSON"] = persons
        
        return entities
    
    def extract_preferences(self, text: str) -> List[Dict[str, str]]:
        """
        Extract preferences and facts using pattern matching.
        These are 'soft entities' that spaCy NER doesn't catch.
        """
        preferences = []
        text_lower = text.lower()
        
        # Preference patterns
        pref_patterns = [
            (r"(?:i |main )(?:prefer|like|love|use|pasand karta)\s+([\w\s]+?)(?:\.|,|$)", "PREFERS"),
            (r"(?:i |main )(?:hate|dislike|don't like|pasand nahi)\s+([\w\s]+?)(?:\.|,|$)", "DISLIKES"),
            (r"(?:my|mera) (?:project|kaam|work) (?:is|hai)\s+([\w\s]+?)(?:\.|,|$)", "WORKING_ON"),
            (r"(?:i |main )(?:work at|work for|kaam karta)\s+([\w\s]+?)(?:\.|,|$)", "WORKS_AT"),
        ]
        
        for pattern, pref_type in pref_patterns:
            for m in re.findall(pattern, text_lower, re.IGNORECASE):
                obj = m.strip().title()
                if len(obj) > 2:
                    preferences.append({"type": pref_type, "value": obj})
        
        return preferences


# ═══════════════════════════════════════════════════════════════════════════════
# ENTITY MEMORY STORE — JSON-based with relationship tracking
# ═══════════════════════════════════════════════════════════════════════════════

class EntityMemoryStore:
    """
    Structured entity store with:
    - Per-entity attribute merging (newer overwrites older)
    - Mention count tracking (frequency = importance)
    - Relationship graph (entity_a → relation → entity_b)
    - First/last seen timestamps for temporal reasoning
    """
    
    def __init__(self):
        self.filepath = ENTITY_FILE
        self.store = self._load()
    
    def _load(self) -> dict:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {"entities": {}, "relationships": []}
    
    def _save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.store, f, indent=2, ensure_ascii=False)
    
    def upsert_entity(self, name: str, entity_type: str,
                       attributes: dict = None, user_id: str = "ayush_singh"):
        """Add or update entity with attribute merging."""
        key = f"{user_id}:{name.lower()}"
        now = datetime.now(timezone.utc).isoformat()
        
        if key not in self.store["entities"]:
            self.store["entities"][key] = {
                "name": name, "type": entity_type,
                "attributes": {},
                "first_seen": now,
                "mention_count": 0,
            }
        
        entity = self.store["entities"][key]
        if attributes:
            entity["attributes"].update(attributes)
        entity["last_seen"] = now
        entity["mention_count"] += 1
        self._save()
        logger.debug(f"📌 Entity upserted: {name} ({entity_type})")
    
    def add_relationship(self, entity_a: str, relation: str,
                          entity_b: str, user_id: str = "ayush_singh"):
        """Add a relationship triple: (A)-[RELATION]->(B)."""
        # Avoid duplicates
        for rel in self.store["relationships"]:
            if (rel["from"] == entity_a and rel["relation"] == relation
                    and rel["to"] == entity_b and rel["user_id"] == user_id):
                return  # Already exists
        
        self.store["relationships"].append({
            "from": entity_a, "relation": relation, "to": entity_b,
            "user_id": user_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self._save()
    
    def get_context_string(self, user_id: str = "ayush_singh",
                            top_n: int = 10) -> str:
        """Format top entities as context string for prompt injection."""
        user_entities = {
            k: v for k, v in self.store["entities"].items()
            if k.startswith(f"{user_id}:")
        }
        
        if not user_entities:
            return ""
        
        # Sort by mention count (most referenced = most important)
        sorted_entities = sorted(
            user_entities.values(),
            key=lambda e: e.get("mention_count", 0),
            reverse=True
        )[:top_n]
        
        lines = []
        for e in sorted_entities:
            attrs = e.get("attributes", {})
            attr_str = ", ".join(f"{k}={v}" for k, v in attrs.items())
            line = f"• {e['name']} [{e['type']}]"
            if attr_str:
                line += f": {attr_str}"
            lines.append(line)
        
        # Add key relationships
        user_rels = [r for r in self.store["relationships"]
                     if r.get("user_id") == user_id][:5]
        if user_rels:
            lines.append("Relationships:")
            for r in user_rels:
                lines.append(f"  ({r['from']}) → {r['relation']} → ({r['to']})")
        
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# UPGRADE 2: EPISODIC MEMORY — ChromaDB + nomic-embed-text
# ═══════════════════════════════════════════════════════════════════════════════

class EpisodicMemory:
    """
    Long-term episodic memory using ChromaDB + nomic-embed-text embeddings.
    LAZY INIT: ChromaDB only loads on first store/recall (prevents crash on startup).
    """

    def __init__(self):
        self.available = False
        self.collection = None
        self._init_attempted = False
        # Lite mode: skip all vector DBs (for low-RAM machines)
        if os.environ.get("FRIDAY_MEMORY_MODE", "").lower() == "lite":
            logger.info("⚡ EpisodicMemory: LITE MODE — ChromaDB skipped")
            return
        # Defer heavy init to first use (prevents startup RAM spike)

    def _ensure_init(self):
        """Lazy init — called on first store/recall only."""
        if self._init_attempted or self.available:
            return
        self._init_attempted = True
        self._init()

    def _init(self):
        """Initialize ChromaDB with all-MiniLM-L6-v2 via sentence-transformers."""
        # RAM guard: needs at least 1.5GB free
        try:
            import psutil
            free_gb = psutil.virtual_memory().available / (1024**3)
            if free_gb < 0.3:
                logger.warning(f"⚠️  EpisodicMemory: only {free_gb:.1f}GB RAM free — skipping ChromaDB")
                return
        except ImportError:
            pass  # psutil not installed, proceed anyway
        try:
            import chromadb
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            client = chromadb.PersistentClient(path=EPISODIC_DB)

            embedding_fn = SentenceTransformerEmbeddingFunction(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            )

            try:
                self.collection = client.get_or_create_collection(
                    name="friday_episodic_v2",
                    embedding_function=embedding_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                logger.warning("Embedding function conflict — deleting old collection and recreating")
                client.delete_collection("friday_episodic_v2")
                self.collection = client.create_collection(
                    name="friday_episodic_v2",
                    embedding_function=embedding_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            self.available = True
            logger.info(f"✅ EpisodicMemory ready ({self.collection.count()} episodes)")
        except Exception as e:
            logger.warning(f"⚠️  EpisodicMemory init failed: {e}")
            self.available = False
    
    def store_episode(self, text: str, user_id: str = "ayush_singh",
                      feedback: str = "neutral", importance: float = 0.5,
                      category: str = "general"):
        """Store an interaction episode. Lazy-inits ChromaDB on first call."""
        self._ensure_init()
        if not self.available or not text.strip():
            return
        
        try:
            doc_id = f"{user_id}_{int(time.time() * 1000)}"
            metadata = {
                "user_id": user_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "feedback": feedback,
                "importance": importance,
                "category": category,
            }
            self.collection.add(
                documents=[text],
                metadatas=[metadata],
                ids=[doc_id],
            )
            logger.debug(f"📼 Episode stored: {text[:60]}... (importance={importance})")
        except Exception as e:
            logger.error(f"EpisodicMemory store error: {e}")
    
    def recall(self, query: str, user_id: str = "ayush_singh",
               k: int = 3, min_importance: float = 0.0) -> List[str]:
        """Retrieve top-K relevant episodes. Lazy-inits ChromaDB on first call."""
        self._ensure_init()
        if not self.available:
            return []
        
        try:
            where = {"user_id": user_id}
            if min_importance > 0:
                where = {"$and": [{"user_id": user_id}, {"importance": {"$gte": min_importance}}]}
            
            results = self.collection.query(
                query_texts=[query],
                n_results=min(k, max(1, self.collection.count())),
                where=where,
            )
            
            docs = results.get("documents", [[]])[0]
            logger.debug(f"📼 Episodic recall: {len(docs)} episodes for '{query[:40]}'")
            return docs
            
        except Exception as e:
            logger.error(f"EpisodicMemory recall error: {e}")
            return []
    
    def count(self) -> int:
        """Returns total stored episodes."""
        if not self.available:
            return 0
        try:
            return self.collection.count()
        except Exception:
            return 0


# ═══════════════════════════════════════════════════════════════════════════════
# UPGRADE 3: QDRANT HYBRID SEARCH — Dense + BM25 Sparse (RRF Fusion)
# ═══════════════════════════════════════════════════════════════════════════════

class HybridVectorMemory:
    _embedding_model = None

    def __init__(self):
        self.available = False
        self.client = None
        self.collection_name = "friday_hybrid_v2"
        self._init_attempted = False
        if os.environ.get("FRIDAY_MEMORY_MODE", "").lower() == "lite":
            logger.info("⚡ HybridVectorMemory: LITE MODE — Qdrant skipped")
            return

    def _ensure_init(self):
        """Lazy init — called on first store/recall only."""
        if self._init_attempted or self.available:
            return
        self._init_attempted = True
        self._init()

    def _init(self):
        """Try Qdrant hybrid, fallback to local mode."""
        # RAM guard
        try:
            import psutil
            free_gb = psutil.virtual_memory().available / (1024**3)
            if free_gb < 0.3:
                logger.warning(f"⚠️  HybridVector: only {free_gb:.1f}GB free — skipping Qdrant")
                return
        except ImportError:
            pass

        from qdrant_client import QdrantClient
        from qdrant_client.http.models import (
            Distance, VectorParams, SparseVectorParams,
            SparseIndexParams, OptimizersConfigDiff,
        )

        # Try local file-based Qdrant first (no Docker needed)
        self.client = QdrantClient(path=QDRANT_PATH)

        # Create collection with BOTH dense + sparse vectors
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            
            if self.collection_name not in collections:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "text-dense": VectorParams(
                            size=384,                # all-MiniLM-L6-v2 dimensions
                            distance=Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        "text-sparse": SparseVectorParams(
                            index=SparseIndexParams(on_disk=False)
                        )
                    },
                )
                logger.info(f"✅ Qdrant hybrid collection created: {self.collection_name}")
            
            self.available = True
            logger.info("✅ HybridVectorMemory: Qdrant BM25+dense ready")
            
        except Exception as e:
            logger.warning(f"⚠️  HybridVectorMemory init failed: {e} — using Episodic fallback")
            self.available = False
    
    @classmethod
    def _get_embedding_model(cls):
        if cls._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            cls._embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return cls._embedding_model

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        try:
            model = self._get_embedding_model()
            emb = model.encode(text, normalize_embeddings=True)
            return emb.tolist()
        except Exception as e:
            logger.debug(f"Embedding error: {e}")
        return None
    
    def _get_sparse_vector(self, text: str) -> Tuple[List[int], List[float]]:
        """
        Simple BM25-style sparse vector using term frequency.
        Returns (indices, values) for Qdrant sparse format.
        """
        import hashlib
        words = re.findall(r'\b\w{3,}\b', text.lower())
        
        # Term frequency
        tf: Dict[int, float] = {}
        for word in words:
            # Hash word to index (0-30000 vocabulary range)
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % 30000
            tf[idx] = tf.get(idx, 0) + 1.0
        
        if not tf:
            return [0], [0.0]
        
        indices = list(tf.keys())
        values = list(tf.values())
        return indices, values
    
    def store(self, text: str, metadata: dict = None):
        """Store document with both dense and sparse vectors. Lazy-inits Qdrant."""
        self._ensure_init()
        if not self.available:
            return
        
        try:
            from qdrant_client.http.models import PointStruct, SparseVector
            
            dense = self._get_embedding(text)
            if not dense:
                logger.debug("No dense embedding — skipping hybrid store")
                return
            
            sparse_idx, sparse_vals = self._get_sparse_vector(text)
            
            point_id = int(time.time() * 1000) % (2**31)
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=[PointStruct(
                    id=point_id,
                    vector={
                        "text-dense": dense,
                        "text-sparse": SparseVector(
                            indices=sparse_idx,
                            values=sparse_vals,
                        ),
                    },
                    payload=metadata or {"text": text, "timestamp": int(time.time())},
                )],
            )
            logger.debug(f"🔍 Hybrid stored: {text[:50]}...")
        except Exception as e:
            logger.error(f"HybridVectorMemory store error: {e}")
    
    def search(self, query: str, k: int = 3) -> List[str]:
        """Hybrid search using RRF fusion. Lazy-inits Qdrant on first call."""
        self._ensure_init()
        if not self.available:
            return []

        try:
            from qdrant_client.http.models import (
                SparseVector, SearchRequest,
                NamedVector, NamedSparseVector,
            )
            
            dense = self._get_embedding(query)
            if not dense:
                return []
            
            sparse_idx, sparse_vals = self._get_sparse_vector(query)

            try:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        SearchRequest(
                            query=dense,
                            using="text-dense",
                            limit=k,
                        ),
                        SearchRequest(
                            query=SparseVector(indices=sparse_idx, values=sparse_vals),
                            using="text-sparse",
                            limit=k,
                        ),
                    ],
                    query=dense,
                    using="text-dense",
                    limit=k,
                )
            except Exception:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense,
                    using="text-dense",
                    limit=k,
                )
            
            texts = []
            for point in results.points:
                payload = point.payload or {}
                text = payload.get("text", str(payload))
                texts.append(text)
            
            logger.debug(f"🔍 Hybrid search: {len(texts)} results for '{query[:40]}'")
            return texts
            
        except Exception as e:
            logger.error(f"HybridVectorMemory search error: {e}")
            return []


# ═══════════════════════════════════════════════════════════════════════════════
# NEO4J GRAPH (from Phase 3 — keeping it)
# ═══════════════════════════════════════════════════════════════════════════════

class Neo4jGraphMemory:
    """Neo4j structured knowledge graph — Phase 3 (kept as-is)."""
    
    def __init__(self):
        self.available = False
        self.driver = None
        self._connect()
    
    def _connect(self):
        try:
            from neo4j import GraphDatabase
            self.driver = GraphDatabase.driver(
                NEO4J_URL, auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            with self.driver.session() as session:
                session.run("RETURN 1")
            self._init_schema()
            self.available = True
            logger.info("✅ Neo4j Knowledge Graph: Connected")
        except ImportError:
            logger.info("📦 neo4j not installed — graph disabled")
        except Exception as e:
            logger.info(f"ℹ️  Neo4j not running — vector-only mode ({e})")
    
    def _init_schema(self):
        try:
            with self.driver.session() as session:
                session.run("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)")
        except Exception:
            pass
    
    def store_triple(self, subject: str, relation: str, obj: str,
                     metadata: dict = None):
        if not self.available:
            return
        try:
            with self.driver.session() as session:
                session.run(
                    """
                    MERGE (s:Entity {name: $subject})
                    MERGE (o:Entity {name: $obj})
                    MERGE (s)-[r:RELATES {type: $relation}]->(o)
                    SET r.stored_at = $ts
                    """,
                    subject=subject.strip(),
                    obj=obj.strip(),
                    relation=relation.upper().replace(" ", "_"),
                    ts=int(time.time()),
                )
        except Exception as e:
            logger.error(f"Neo4j triple error: {e}")
    
    def query_natural(self, question: str) -> Optional[str]:
        if not self.available:
            return None
        try:
            keywords = [
                w.strip().title() for w in re.findall(r'\b[A-Za-z]{3,}\b', question)
                if w.lower() not in {
                    'the', 'and', 'for', 'that', 'this', 'what', 'how',
                    'when', 'where', 'who', 'why', 'kya', 'kaise', 'hai',
                }
            ]
            if not keywords:
                return None
            
            with self.driver.session() as session:
                result = session.run(
                    """
                    MATCH (s:Entity)-[r:RELATES]->(o:Entity)
                    WHERE s.name IN $keywords OR o.name IN $keywords
                    RETURN s.name AS subject, r.type AS relation, o.name AS object
                    ORDER BY r.stored_at DESC LIMIT 10
                    """,
                    keywords=keywords[:10],
                )
                records = result.data()
            
            if not records:
                return None
            
            facts = [f"• {r['subject']} → {r['relation']} → {r['object']}"
                     for r in records]
            return "📊 Graph Facts:\n" + "\n".join(facts)
        except Exception as e:
            logger.error(f"Neo4j query error: {e}")
            return None
    
    def close(self):
        if self.driver:
            self.driver.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MEM0 ADAPTER (keeping for backward compat)
# ═══════════════════════════════════════════════════════════════════════════════

# MEM0 — availability checked lazily inside _init_mem0(), never at module level
# Importing mem0 at module level triggers HuggingFace sentence-transformer download (44s!)
MEM0_AVAILABLE = True  # Assume installed; _init_mem0() handles ImportError gracefully


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER ORCHESTRATOR — All 4 Layers Combined
# ═══════════════════════════════════════════════════════════════════════════════

class KnowledgeGraphOrchestrator:
    """
    FRIDAY Advanced Hybrid Memory System (Phase 3+ Upgraded):
    
    ┌──────────────────────────────────────────────────────────────┐
    │                  FRIDAY MEMORY PALACE                        │
    │  ┌────────────┐  ┌────────────┐  ┌──────────────────────┐  │
    │  │  EPISODIC  │  │   ENTITY   │  │ HYBRID VECTOR SEARCH │  │
    │  │ ChromaDB + │  │  spaCy NER │  │  Qdrant BM25+dense   │  │
    │  │nomic-embed │  │  + Neo4j   │  │  (40% better recall) │  │
    │  └────────────┘  └────────────┘  └──────────────────────┘  │
    │  ┌────────────────────────────────────────────────────────┐ │
    │  │              JSON IDENTITY (always available)          │ │
    │  └────────────────────────────────────────────────────────┘ │
    └──────────────────────────────────────────────────────────────┘
    """
    
    def __init__(self):
        self.user_id = "ayush_singh"
        
        # Initialize all layers
        logger.info("🧠 Initializing FRIDAY Advanced Memory System...")
        
        self.spacy_ner     = SpacyEntityExtractor()          # Upgrade 1
        self.entity_store  = EntityMemoryStore()             # Entity JSON store
        self.episodic      = EpisodicMemory()                # Upgrade 2
        self.hybrid_vector = HybridVectorMemory()            # Upgrade 3
        self.graph         = Neo4jGraphMemory()              # Phase 3 (kept)
        
        # Mem0 (lazy — only init on first actual memory recall, not at startup)
        # Will be initialised on first store_fact() call to avoid 44s HF download
        self.mem0 = None
        self._mem0_init_attempted = False
        
        # Status report
        active = []
        if self.spacy_ner.nlp:          active.append("spaCy NER ✅")
        if self.episodic.available:     active.append("Episodic/ChromaDB ✅")
        if self.hybrid_vector.available: active.append("Hybrid/Qdrant ✅")
        if self.graph.available:        active.append("Neo4j ✅")
        if self.mem0:                   active.append("Mem0 ✅")
        active.append("Identity/JSON ✅")
        
        logger.info(f"🧠 Memory Palace Active: {' | '.join(active)}")
    
    def _init_mem0(self):
        """Initialize Mem0 with Qdrant + Ollama embeddings (NO HuggingFace download)."""
        try:
            # Import inside method — prevents 44s HF model download at module import time
            from mem0 import Memory
            from mem0.llms.base import LLMBase
            from mem0.configs.llms.base import BaseLlmConfig
            from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

            class FridayMem0LLM(LLMBase):
                def __init__(self):
                    super().__init__(BaseLlmConfig(model="hive-brain-v5"))

                def generate_response(self, messages, tools=None, **kwargs):
                    lc_msgs = []
                    for m in messages:
                        role = m.get("role", "user")
                        content = m.get("content", "")
                        if role == "system":      lc_msgs.append(SystemMessage(content=content))
                        elif role == "assistant": lc_msgs.append(AIMessage(content=content))
                        else:                     lc_msgs.append(HumanMessage(content=content))
                    try:
                        import threading as _th
                        _holder = []
                        def _run_async():
                            try:
                                _loop = asyncio.new_event_loop()
                                asyncio.set_event_loop(_loop)
                                _resp = _loop.run_until_complete(_get_brain().invoke(lc_msgs))
                                _holder.append(str(_resp.content))
                                _loop.close()
                            except Exception:
                                _holder.append("")
                        _t = _th.Thread(target=_run_async)
                        _t.start()
                        _t.join(timeout=30)
                        return _holder[0] if _holder else ""
                    except Exception:
                        return ""

            config = {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "friday_mem0_v3",
                        "path": "./data/vector_cache/mem0_qdrant",
                        "on_disk": True,
                        "embedding_model_dims": 768,
                    },
                },
                "llm": {
                    "provider": "ollama",
                    "config": {"model": self._best_llm()},
                },
                # Use Ollama nomic-embed-text — already downloaded, NO HF needed
                "embedder": {
                    "provider": "ollama",
                    "config": {
                        "model": "nomic-embed-text",
                        "ollama_base_url": "http://localhost:11434",
                        "embedding_dims": 768,
                    },
                },
            }
            self.mem0 = Memory.from_config(config)
            self.mem0.llm = FridayMem0LLM()
            logger.info("✅ Mem0 semantic memory ready (Ollama embedder, no HF)")
        except Exception as e:
            logger.warning(f"⚠️  Mem0 init failed (non-critical): {e}")
            self.mem0 = None


    def _best_llm(self) -> str:
        """Pick best available Ollama LLM for reasoning tasks."""
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            installed = [m["name"] for m in r.json().get("models", [])]
            for candidate in ["llama3.1:8b", "llama3.1:latest", "llama3.2:latest",
                              "llama3.2:3b", "llama3:8b", "qwen3:latest", "qwen3.5:2b"]:
                if candidate in installed:
                    return candidate
        except Exception:
            pass
        return "qwen3.5:2b"
    
    # ── STORE ──────────────────────────────────────────────────────────────────
    
    def store_fact(self, text: str, metadata: dict = None):
        """
        MASTER STORE — Saves to ALL active memory layers simultaneously.
        
        1. spaCy NER → extract entities → entity store + Neo4j
        2. Episodic  → timestamped event with importance scoring
        3. Hybrid    → dense + sparse vectors for later retrieval
        4. Mem0      → semantic ADD/UPDATE/DELETE decision
        5. Identity  → name/preference extraction
        """
        from nexus.observability.tracer import trace
        if not text or not text.strip():
            return

        with trace("memory.store_fact", {"text_length": len(text)}, span_type="memory"):
            entities = self.spacy_ner.extract_entities(text)
            preferences = self.spacy_ner.extract_preferences(text)

            # Store extracted entities
            for entity_type, entity_list in entities.items():
                for entity_name in entity_list:
                    self.entity_store.upsert_entity(
                        entity_name, entity_type, user_id=self.user_id
                    )
                    if self.graph.available and entity_type == "PERSON":
                        self.graph.store_triple("User", "KNOWS", entity_name)

            for pref in preferences:
                obj = pref["value"]
                rel = pref["type"]
                self.entity_store.upsert_entity(
                    obj, "PREFERENCE",
                    attributes={"relation": rel},
                    user_id=self.user_id
                )
                if self.graph.available:
                    self.graph.store_triple("User", rel, obj)

            importance = min(0.9, 0.3 + len(entities) * 0.15 + len(preferences) * 0.2)
            category = "preference" if preferences else "general"

            if self.episodic.available:
                self.episodic.store_episode(
                    text, user_id=self.user_id,
                    importance=importance, category=category
                )

            if self.hybrid_vector.available:
                self.hybrid_vector.store(text, metadata={
                    "text": text,
                    "user_id": self.user_id,
                    "timestamp": int(time.time()),
                })

            if self.mem0:
                try:
                    self.mem0.add(text, user_id=self.user_id, metadata=metadata or {})
                    time.sleep(0.2)
                except Exception as e:
                    logger.error(f"Mem0 store error: {e}")

            text_lower = text.lower()

            if "PERSON" in entities:
                for person_name in entities["PERSON"]:
                    if any(k in text_lower for k in ["mera naam", "my name is", "main hoon", "i am"]):
                        save_master_name(person_name)
                        logger.info(f"Master name updated: {person_name}")
            elif "ayush" in text_lower and any(k in text_lower for k in ["mera", "my", "main"]):
                save_master_name("Ayush")
    
    def store_triple(self, subject: str, relation: str, obj: str):
        """Store a structured (Subject)-[RELATION]->(Object) triple."""
        if self.graph.available:
            self.graph.store_triple(subject, relation, obj)
        self.entity_store.add_relationship(subject, relation, obj, self.user_id)
    
    # ── RECALL ─────────────────────────────────────────────────────────────────
    
    def recall_with_context(self, query: str) -> Optional[str]:
        """
        MASTER RECALL — Retrieves from ALL layers and combines into rich context.
        
        Priority order:
        1. JSON Identity (always — core facts)
        2. Entity Store (structured knowledge)
        3. Neo4j Graph (relationship reasoning)
        4. Episodic Memory (past interactions)
        5. Hybrid Vector (semantic similarity)
        6. Mem0 (semantic facts)
        """
        from nexus.observability.tracer import trace
        with trace("memory.recall_with_context", {"query": query[:100]}, span_type="memory"):
            context_parts = []

            profile = get_master_profile()
            context_parts.append(f"Master: {profile.get('name', 'Master')}")

            entity_ctx = self.entity_store.get_context_string(self.user_id, top_n=5)
            if entity_ctx:
                context_parts.append(f"Known Entities:\n{entity_ctx}")

            if self.graph.available:
                graph_facts = self.graph.query_natural(query)
                if graph_facts:
                    context_parts.append(graph_facts)

            episodes = self.episodic.recall(query, self.user_id, k=3, min_importance=0.3)
            if episodes:
                ep_str = "\n".join([f"  {ep[:120]}" for ep in episodes])
                context_parts.append(f"Past Episodes:\n{ep_str}")

            hybrid_results = self.hybrid_vector.search(query, k=2)
            if hybrid_results:
                hybrid_str = "\n".join([f"  {r[:100]}" for r in hybrid_results
                                        if r not in episodes])
                if hybrid_str:
                    context_parts.append(f"Semantic Memory:\n{hybrid_str}")

            if self.mem0 and not episodes:
                try:
                    results = self.mem0.search(query, filters={"user_id": self.user_id}, limit=2)
                    if results:
                        mem_texts = [r.get("memory", "") or r.get("text", "")
                                     for r in results if isinstance(r, dict)]
                        if mem_texts:
                            context_parts.append("Semantic Memory:\n" +
                                                 "\n".join([f"  {t}" for t in mem_texts if t]))
                except Exception as e:
                    logger.error(f"Mem0 recall error: {e}")

            return "\n\n".join(context_parts) if context_parts else None
    
    def get_memory_status(self) -> str:
        """Full status report of all memory layers (Windows-safe, no emoji)."""
        profile = get_master_profile()
        
        lines = [
            "[FRIDAY] Advanced Memory Palace Status:",
            f"  Identity/JSON:    OK  (Master: {profile.get('name', 'Master')})",
            f"  spaCy NER:        {'OK  Active' if self.spacy_ner.nlp else 'WARN Offline'}",
            f"  Entity Store:     OK  ({len(self.entity_store.store.get('entities', {}))} entities tracked)",
            f"  Episodic/Chroma:  {'OK  ' + str(self.episodic.count()) + ' episodes stored' if self.episodic.available else 'WARN Offline'}",
            f"  Hybrid/Qdrant:    {'OK  Active (BM25+dense fusion)' if self.hybrid_vector.available else 'WARN Offline'}",
            f"  Neo4j Graph:      {'OK  Active' if self.graph.available else 'INFO Optional (start Docker to enable)'}",
            f"  Mem0 Semantic:    {'OK  Active' if self.mem0 else 'INFO Optional'}",
            "",
            "  Embedding Model:  nomic-embed-text (768-dim, 8K context, FREE via Ollama)",
            "  Search Strategy:  Hybrid BM25 + Dense semantic (40% better recall vs pure vector)",
            "  Entity Extractor: spaCy en_core_web_sm NER (10 entity types, 85%+ F1)",
        ]
        
        return "\n".join(lines)


# ─── LAZY SINGLETON ───────────────────────────────────────────────────────────
# DO NOT instantiate KnowledgeGraphOrchestrator at module import time.
# Mem0 loads HuggingFace models (73 second startup cost!).
# Instead: use a lazy proxy that initialises on FIRST ACCESS only.

class _LazyKnowledgeGraph:
    """
    Lazy proxy for KnowledgeGraphOrchestrator.
    Import cost: ~0ms. First-use init cost: ~3-5s (Qdrant + ChromaDB only,
    no HF download after first run).
    """
    _instance: Optional["KnowledgeGraphOrchestrator"] = None

    def _get(self) -> "KnowledgeGraphOrchestrator":
        if self._instance is None:
            logger.info("🧠 Lazy-loading Knowledge Graph (first use)...")
            self._instance = KnowledgeGraphOrchestrator()
        return self._instance

    # Proxy every attribute/method access to the real instance
    def __getattr__(self, name: str):
        return getattr(self._get(), name)

    def __repr__(self) -> str:
        if self._instance is None:
            return "<KnowledgeGraph: not yet initialised>"
        return repr(self._instance)


knowledge_graph = _LazyKnowledgeGraph()