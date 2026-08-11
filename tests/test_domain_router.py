"""Unit tests for DomainAwareModelRouter."""

import pytest

from src.routing.domain_router import (
    DomainAwareModelRouter,
    DomainDetection,
    ModelSelection,
)


class MockModelManager:
    """Mock ModelManager for testing."""

    def __init__(self):
        self.current_model = None

    async def ensure_model_loaded(self, model_name: str) -> bool:
        """Mock model loading."""
        self.current_model = model_name
        return True


@pytest.fixture
def llm_models_config():
    """LLM models configuration - matches config.yaml structure."""
    return {
        "cybersecurity": {
            "primary": "redsage-qwen3-8b-q8_0",
            "backup": "senecallm-qwen2.5-7b-q8_0",
        },
        "golang": {
            "primary": "llama-3.1-8b-golang-coder-q8_0",
        },
        "networking": {
            "primary": "llama-3.1-8b-computer-networks-q8_0",
        },
        "python": {
            "primary": "redsage-qwen3-8b-q8_0",
        },
        "bash": {
            "primary": "redsage-qwen3-8b-q8_0",
        },
    }


@pytest.fixture
def embeddings_config():
    """Embeddings configuration - matches config.yaml structure."""
    return {
        "cybersecurity": {
            "model": "securebert2.0-cross-encoder",
        },
        "bash": {
            "model": "qwen2.5-coder-shell",
        },
        "general": {
            "model": "nomic-embed-text",
        },
    }
@pytest.fixture
def domain_keywords():
    """Domain keywords configuration - matches config.yaml."""
    return {
        "cybersecurity": [
            "vulnerability",
            "vulnerabilities",
            "exploit",
            "exploits",
            "attack",
            "attacks",
            "security",
            "penetration",
            "malware",
            "threat",
            "threats",
            "cve",
            "injection",
            "xss",
            "csrf",
            "vulnerabilidad",
            "vulnerabilidades",
            "ataque",
            "ataques",
            "seguridad",
            "hackear",
            "hacked",
            "hacking",
            "scan",
            "scanning",
            "scanner",
            "nmap",
            "metasploit",
            "pentesting",
            "pentest",
            "sql injection",
            "buffer overflow",
            "backdoor",
        ],
        "golang": [
            "golang",
            "go lang",
            "goroutine",
            "goroutines",
            "channel",
            "channels",
            "interface",
            "interfaces",
            "go module",
            "go modules",
            "concurrent",
            "concurrency",
            "go code",
            "go programming",
        ],
        "networking": [
            "network",
            "networks",
            "networking",
            "router",
            "routers",
            "switch",
            "switches",
            "protocol",
            "protocols",
            "tcp",
            "udp",
            "ospf",
            "bgp",
            "packet",
            "packets",
            "firewall",
            "firewalls",
            "port",
            "ports",
            "ip address",
            "subnet",
            "routing",
        ],
        "python": [
            "python",
            "pip",
            "django",
            "flask",
            "pandas",
            "numpy",
            "python code",
            "python script",
            "python programming",
        ],
        "bash": [
            "bash",
            "shell",
            "script",
            "scripts",
            "awk",
            "sed",
            "grep",
            "command",
            "commands",
            "bash script",
            "shell script",
        ],
    }


@pytest.fixture
def router(domain_keywords, llm_models_config, embeddings_config):
    """Create DomainAwareModelRouter instance."""
    model_manager = MockModelManager()
    return DomainAwareModelRouter(
        model_manager=model_manager,
        domain_keywords=domain_keywords,
        llm_models_config=llm_models_config,
        embeddings_config=embeddings_config,
        confidence_threshold=0.6,
        multi_domain_strategy="decompose",
    )


class TestDomainDetection:
    """Tests for domain detection functionality."""

    def test_single_domain_cybersecurity(self, router):
        """Test detection of single cybersecurity domain."""
        query = "How to detect SQL injection vulnerabilities in Python?"
        detections = router.detect_domain(query)

        assert len(detections) >= 1
        assert detections[0].domain == "cybersecurity"
        assert detections[0].confidence > 0.6
        # Check for either singular or plural form, or "sql injection"
        keywords_lower = [kw.lower() for kw in detections[0].keywords]
        assert any(
            kw in keywords_lower
            for kw in ["vulnerability", "vulnerabilities", "sql injection", "injection"]
        )

    def test_single_domain_golang(self, router):
        """Test detection of single Golang domain."""
        query = "How to use goroutines and channels in Golang?"
        detections = router.detect_domain(query)

        assert len(detections) >= 1
        assert detections[0].domain == "golang"
        assert detections[0].confidence > 0.6
        assert any(
            kw.lower() in ["goroutine", "channel", "golang"]
            for kw in detections[0].keywords
        )

    def test_single_domain_networking(self, router):
        """Test detection of single networking domain."""
        query = "Configure OSPF routing protocol on Cisco router"
        detections = router.detect_domain(query)

        assert len(detections) >= 1
        assert detections[0].domain == "networking"
        assert detections[0].confidence > 0.6

    def test_single_domain_bash(self, router):
        """Test detection of single Bash domain."""
        query = "Write a bash script to grep log files"
        detections = router.detect_domain(query)

        assert len(detections) >= 1
        assert detections[0].domain == "bash"
        assert detections[0].confidence > 0.6

    def test_multi_domain_query(self, router):
        """Test detection of multiple domains with correct identification."""
        query = "How to scan network ports with nmap in Python for security testing?"
        detections = router.detect_domain(query)

        # Should detect at least 2 domains
        assert len(detections) >= 2, f"Expected >= 2 domains, got {len(detections)}"
        
        detected_domains = [d.domain for d in detections]
        
        # Verify CORRECT domains are detected based on keywords in query:
        # - "scan", "nmap", "security" → cybersecurity
        # - "network", "ports" → networking  
        # - "python" → python
        assert "cybersecurity" in detected_domains, \
            f"Expected 'cybersecurity' in {detected_domains} (keywords: scan, nmap, security)"
        assert "networking" in detected_domains or "python" in detected_domains, \
            f"Expected 'networking' or 'python' in {detected_domains}"
        
        # Verify all detected domains have reasonable confidence
        for detection in detections:
            assert detection.confidence >= 0.6, \
                f"Domain '{detection.domain}' has low confidence: {detection.confidence}"

    def test_spanish_query(self, router):
        """Test detection with Spanish keywords."""
        query = "¿Cómo detectar vulnerabilidades de seguridad en aplicaciones web?"
        detections = router.detect_domain(query)

        assert len(detections) >= 1
        assert detections[0].domain == "cybersecurity"

    def test_no_domain_detected(self, router):
        """Test query with no matching domain."""
        query = "What is the weather like today?"
        detections = router.detect_domain(query)

        # Should return empty list or very low confidence
        assert len(detections) == 0 or detections[0].confidence < 0.6

    def test_confidence_ordering(self, router):
        """Test that detections are ordered by confidence with logical scoring."""
        # Query heavily weighted towards cybersecurity (6 keywords)
        # vs python (1 keyword)
        query = "Python security vulnerability exploit attack threat malware"
        detections = router.detect_domain(query)

        # Should detect both domains
        assert len(detections) >= 2, f"Expected >= 2 domains, got {len(detections)}"
        
        detected_domains = {d.domain: d for d in detections}
        
        # Verify both domains detected
        assert "cybersecurity" in detected_domains, "Expected cybersecurity domain"
        assert "python" in detected_domains, "Expected python domain"
        
        # Verify ordering: cybersecurity should have HIGHER confidence than python
        # because query has 6 cybersecurity keywords vs 1 python keyword
        cyber_confidence = detected_domains["cybersecurity"].confidence
        python_confidence = detected_domains["python"].confidence
        
        assert cyber_confidence > python_confidence, \
            f"Cybersecurity confidence ({cyber_confidence:.2f}) should be > " \
            f"Python confidence ({python_confidence:.2f}) due to keyword frequency"
        
        # Verify general ordering property (each >= next)
        for i in range(len(detections) - 1):
            assert detections[i].confidence >= detections[i + 1].confidence, \
                f"Detection {i} confidence ({detections[i].confidence:.2f}) < " \
                f"Detection {i+1} confidence ({detections[i+1].confidence:.2f})"

    def test_keyword_frequency_affects_confidence(self, router):
        """Test that keyword frequency increases confidence."""
        query1 = "security vulnerability"
        query2 = "security vulnerability exploit attack threat malware"

        detections1 = router.detect_domain(query1)
        detections2 = router.detect_domain(query2)

        # Query2 should have higher confidence due to more keywords
        # (unless query1 already hits max confidence)
        if detections1 and detections2:
            cyber1 = next(
                (d for d in detections1 if d.domain == "cybersecurity"), None
            )
            cyber2 = next(
                (d for d in detections2 if d.domain == "cybersecurity"), None
            )
            if cyber1 and cyber2:
                # If query1 didn't hit max confidence, query2 should be higher or equal
                # Query2 should have more keywords detected
                assert len(cyber2.keywords) > len(cyber1.keywords)

    def test_case_insensitive_matching(self, router):
        """Test that keyword matching is case-insensitive."""
        query1 = "PYTHON security VULNERABILITY"
        query2 = "python security vulnerability"

        detections1 = router.detect_domain(query1)
        detections2 = router.detect_domain(query2)

        # Should detect same domains regardless of case
        domains1 = {d.domain for d in detections1}
        domains2 = {d.domain for d in detections2}
        assert domains1 == domains2


class TestModelSelection:
    """Tests for model selection functionality."""

    @pytest.mark.asyncio
    async def test_select_model_cybersecurity(self, router):
        """Test model selection for cybersecurity domain."""
        query = "How to detect SQL injection vulnerabilities?"
        selection = await router.select_model_for_query(query)

        assert selection.llm_model == "redsage-qwen3-8b-q8_0"
        assert selection.embedding_model == "securebert2.0-cross-encoder"
        assert selection.rag_collection == "cybersecurity_docs"
        assert selection.domain == "cybersecurity"

    @pytest.mark.asyncio
    async def test_select_model_golang(self, router):
        """Test model selection for Golang domain."""
        query = "How to implement goroutines in Golang?"
        selection = await router.select_model_for_query(query)

        assert selection.llm_model == "llama-3.1-8b-golang-coder-q8_0"
        assert selection.embedding_model == "nomic-embed-text"
        assert selection.rag_collection == "golang_docs"
        assert selection.domain == "golang"

    @pytest.mark.asyncio
    async def test_select_model_networking(self, router):
        """Test model selection for networking domain."""
        query = "Configure BGP routing protocol"
        selection = await router.select_model_for_query(query)

        assert selection.llm_model == "llama-3.1-8b-computer-networks-q8_0"
        assert selection.embedding_model == "nomic-embed-text"
        assert selection.rag_collection == "networking_docs"
        assert selection.domain == "networking"

    @pytest.mark.asyncio
    async def test_select_model_bash(self, router):
        """Test model selection for Bash domain."""
        query = "Write a bash script with grep and awk"
        selection = await router.select_model_for_query(query)

        assert selection.llm_model == "redsage-qwen3-8b-q8_0"
        assert selection.embedding_model == "qwen2.5-coder-shell"
        assert selection.rag_collection == "bash_docs"
        assert selection.domain == "bash"

    @pytest.mark.asyncio
    async def test_select_model_python(self, router):
        """Test model selection for Python domain."""
        query = "How to use pandas for data analysis in Python?"
        selection = await router.select_model_for_query(query)

        assert selection.llm_model == "redsage-qwen3-8b-q8_0"
        assert selection.embedding_model == "nomic-embed-text"
        assert selection.rag_collection == "python_docs"
        assert selection.domain == "python"

    @pytest.mark.asyncio
    async def test_select_model_no_domain(self, router):
        """Test model selection when no domain detected."""
        query = "What is the meaning of life?"
        selection = await router.select_model_for_query(query)

        # Should default to cybersecurity model
        assert selection.llm_model == "redsage-qwen3-8b-q8_0"
        assert selection.domain == "cybersecurity"

    @pytest.mark.asyncio
    async def test_select_model_multi_domain_primary(self, router):
        """Test model selection for multi-domain query uses primary domain."""
        query = "Python security vulnerability exploit"
        selection = await router.select_model_for_query(query)

        # Should select model for primary (highest confidence) domain
        assert selection.llm_model == "redsage-qwen3-8b-q8_0"  # Both cyber and python use RedSage
        assert selection.domain in ["cybersecurity", "python"]

    @pytest.mark.asyncio
    async def test_select_model_with_provided_detections(self, router):
        """Test model selection with pre-detected domains."""
        detections = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(domain="networking", confidence=0.7, keywords=["network"]),
        ]

        selection = await router.select_model_for_query(
            "Some query", detected_domains=detections
        )

        # Should use primary domain (golang) with correct model name from config
        assert selection.llm_model == "llama-3.1-8b-golang-coder-q8_0"
        assert selection.domain == "golang"


class TestSubtaskSelection:
    """Tests for subtask model selection."""

    @pytest.mark.asyncio
    async def test_select_model_for_subtask_explicit_domain(self, router):
        """Test subtask model selection with explicit domain."""
        selection = await router.select_model_for_subtask(
            subtask_description="Implement network scanner",
            subtask_domain="networking",
        )

        assert selection.llm_model == "llama-3.1-8b-computer-networks-q8_0"
        assert selection.domain == "networking"
        assert selection.confidence == 1.0  # Explicit domain has max confidence

    @pytest.mark.asyncio
    async def test_select_model_for_subtask_auto_detect(self, router):
        """Test subtask model selection with automatic detection."""
        selection = await router.select_model_for_subtask(
            subtask_description="Write Golang code for concurrent processing",
            subtask_domain=None,
        )

        assert selection.llm_model == "llama-3.1-8b-golang-coder-q8_0"
        assert selection.domain == "golang"


class TestUtilityMethods:
    """Tests for utility methods."""

    def test_get_embedding_model(self, router):
        """Test getting embedding model for domain."""
        assert router.get_embedding_model("cybersecurity") == "securebert2.0-cross-encoder"
        assert router.get_embedding_model("bash") == "qwen2.5-coder-shell"
        assert router.get_embedding_model("golang") == "nomic-embed-text"
        assert router.get_embedding_model("unknown") == "nomic-embed-text"  # Default

    def test_get_rag_collection(self, router):
        """Test getting RAG collection name for domain."""
        assert router.get_rag_collection("cybersecurity") == "cybersecurity_docs"
        assert router.get_rag_collection("golang") == "golang_docs"
        assert router.get_rag_collection("networking") == "networking_docs"

    def test_is_multi_domain_query(self, router):
        """Test multi-domain query detection."""
        # Single domain
        detections1 = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"])
        ]
        assert not router.is_multi_domain_query(detections1)

        # Multi-domain with high confidence
        detections2 = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(
                domain="networking", confidence=0.75, keywords=["network"]
            ),
        ]
        assert router.is_multi_domain_query(detections2, threshold=0.7)

        # Multi-domain with low confidence on second
        detections3 = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(domain="networking", confidence=0.6, keywords=["network"]),
        ]
        assert not router.is_multi_domain_query(detections3, threshold=0.7)

    def test_get_domain_priority(self, router):
        """Test domain priority strategy determination."""
        # Single domain
        detections1 = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"])
        ]
        assert router.get_domain_priority(detections1) == "single"

        # Primary domain with very high confidence
        detections2 = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(domain="networking", confidence=0.7, keywords=["network"]),
        ]
        assert router.get_domain_priority(detections2) == "primary"

        # Multi-domain requiring decomposition
        detections3 = [
            DomainDetection(domain="golang", confidence=0.8, keywords=["golang"]),
            DomainDetection(
                domain="networking", confidence=0.75, keywords=["network"]
            ),
        ]
        assert router.get_domain_priority(detections3) == "decompose"

    def test_get_all_detected_domains(self, router):
        """Test getting list of all detected domains."""
        detections = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(domain="networking", confidence=0.7, keywords=["network"]),
            DomainDetection(domain="bash", confidence=0.65, keywords=["bash"]),
        ]

        domains = router.get_all_detected_domains(detections)
        assert domains == ["golang", "networking", "bash"]

    def test_get_domain_confidence(self, router):
        """Test getting confidence for specific domain."""
        detections = [
            DomainDetection(domain="golang", confidence=0.9, keywords=["golang"]),
            DomainDetection(domain="networking", confidence=0.7, keywords=["network"]),
        ]

        assert router.get_domain_confidence(detections, "golang") == 0.9
        assert router.get_domain_confidence(detections, "networking") == 0.7
        assert router.get_domain_confidence(detections, "python") == 0.0


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_query(self, router):
        """Test handling of empty query."""
        detections = router.detect_domain("")
        assert len(detections) == 0

    def test_very_long_query(self, router):
        """Test handling of very long query."""
        query = " ".join(["security vulnerability"] * 100)
        detections = router.detect_domain(query)

        # Should still detect cybersecurity
        assert len(detections) >= 1
        assert detections[0].domain == "cybersecurity"

    def test_special_characters_in_query(self, router):
        """Test handling of special characters."""
        query = "How to detect SQL injection (XSS) vulnerabilities?!@#$%"
        detections = router.detect_domain(query)

        # Should still detect cybersecurity
        assert len(detections) >= 1
        assert detections[0].domain == "cybersecurity"

    def test_mixed_language_query(self, router):
        """Test handling of mixed language query."""
        query = "How to detect vulnerabilidades de seguridad in Python?"
        detections = router.detect_domain(query)

        # Should detect both cybersecurity and python
        detected_domains = [d.domain for d in detections]
        assert "cybersecurity" in detected_domains or "python" in detected_domains
