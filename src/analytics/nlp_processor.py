"""
Natural Language Processing (NLP) Module
Text classification, sentiment analysis, entity extraction
"""
import time
import logging
import re
import json
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque, Counter

logger = logging.getLogger(__name__)


@dataclass
class NLPConfig:
    """Configuration for NLP processing"""
    enable_sentiment: bool = True           # Enable sentiment analysis
    enable_entities: bool = True           # Enable entity extraction
    enable_classification: bool = True     # Enable text classification
    enable_summarization: bool = True    # Enable alert summarization
    sentiment_threshold: float = 0.3     # Threshold for sentiment
    max_summary_length: int = 5          # Max sentences in summary
    entity_types: List[str] = field(default_factory=lambda: ['person', 'location', 'time', 'object'])
    
    @classmethod
    def from_config(cls, config_path: str = "config/nlp_config.yaml"):
        """Load config from file"""
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


class NLPResult:
    """NLP processing result"""
    text: str
    sentiment: str              # positive, negative, neutral
    sentiment_score: float      # 0-1
    entities: List[Dict]        # Extracted entities
    category: str             # Text category
    confidence: float          # Classification confidence
    keywords: List[str]        # Extracted keywords
    
    def to_dict(self) -> dict:
        return {
            'text': self.text,
            'sentiment': self.sentiment,
            'sentiment_score': self.sentiment_score,
            'entities': self.entities,
            'category': self.category,
            'confidence': self.confidence,
            'keywords': self.keywords
        }


class AlertSummary:
    """Alert summary"""
    timestamp: float
    summary: str
    alert_count: int
    severity: str
    key_events: List[str]
    
    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'summary': self.summary,
            'alert_count': self.alert_count,
            'severity': self.severity,
            'key_events': self.key_events
        }


class NLPProcessor:
    """
    NLP processing for surveillance alerts and text analysis
    Uses rule-based methods and lightweight ML
    """
    
    def __init__(self, config: NLPConfig = None):
        self.config = config or NLPConfig()
        self.enabled = True
        
        # Text history
        self.text_history: deque = deque(maxlen=500)
        
        # Sentiment analysis
        self.positive_words: set = {
            'good', 'great', 'excellent', 'normal', 'ok', 'fine', 'resolved',
            'success', 'healthy', 'optimal', 'stable', 'safe', 'clear'
        }
        self.negative_words: set = {
            'bad', 'critical', 'danger', 'warning', 'alert', 'error', 'fail',
            'anomaly', 'suspicious', 'threat', 'violation', ' breach', 'attack',
            'unauthorized', 'missing', 'lost', 'damage', 'fire', 'weapon'
        }
        self.intensity_words: dict = {
            'very': 1.5, 'extreme': 2.0, 'critical': 2.0, 'severe': 1.8,
            'moderate': 1.2, 'slight': 0.5, 'minor': 0.5
        }
        
        # Entity patterns
        self.entity_patterns: Dict[str, re.Pattern] = {
            'time': re.compile(r'(\d{1,2}:\d{2}|\d{1,2}\s*(am|pm))', re.I),
            'date': re.compile(r'(\d{1,4}[-/]\d{1,2}[-/]\d{1,4})', re.I),
            'number': re.compile(r'(\d+\.?\d*)'),
            'location': re.compile(r'(zone \w+|area \w+|camera \d+)', re.I),
        }
        
        # Alert categories
        self.alert_categories: Dict[str, List[str]] = {
            'security': ['weapon', 'breach', 'unauthorized', 'intrusion', 'attack'],
            'safety': ['fire', 'smoke', 'fall', 'accident', 'injury', 'hazard'],
            'behavioral': ['aggression', 'stalking', 'loitering', 'running', 'fall'],
            'technical': ['error', 'fail', 'offline', 'disconnect', 'timeout'],
            'system': ['restart', 'update', 'maintenance', 'health', 'cpu']
        }
        
        # Processing state
        self.sentiment_history: deque = deque(maxlen=100)
        self.category_history: deque = deque(maxlen=100)
        self.alert_count = 0
        
        # Callbacks
        self.callbacks: List[Callable] = []
        
    def register_callback(self, callback: Callable):
        """Register callback for NLP results"""
        self.callbacks.append(callback)
        
    def process_text(self, text: str) -> NLPResult:
        """
        Process text and return NLP analysis
        """
        # Store in history
        self.text_history.append(text)
        
        # Sentiment analysis
        sentiment = 'neutral'
        sentiment_score = 0.5
        
        if self.config.enable_sentiment:
            sentiment, sentiment_score = self._analyze_sentiment(text)
            self.sentiment_history.append((sentiment, sentiment_score))
            
        # Entity extraction
        entities = []
        if self.config.enable_entities:
            entities = self._extract_entities(text)
            
        # Category classification
        category = 'general'
        confidence = 0.5
        
        if self.config.enable_classification:
            category, confidence = self._classify_text(text)
            self.category_history.append(category)
            
        # Keyword extraction
        keywords = self._extract_keywords(text)
        
        return NLPResult(
            text=text,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            entities=entities,
            category=category,
            confidence=confidence,
            keywords=keywords
        )
        
    def _analyze_sentiment(self, text: str) -> Tuple[str, float]:
        """Analyze sentiment of text"""
        words = text.lower().split()
        
        positive_count = 0
        negative_count = 0
        intensity = 1.0
        
        for i, word in enumerate(words):
            # Check for intensity modifiers
            if word in self.intensity_words:
                intensity = self.intensity_words[word]
                continue
                
            if word in self.positive_words:
                positive_count += 1
            elif word in self.negative_words:
                negative_count += 1
                
        # Calculate sentiment score
        total = positive_count + negative_count
        if total == 0:
            return 'neutral', 0.5
            
        score = (positive_count * intensity) / (total * intensity + 1)
        
        # Determine sentiment
        if score > 0.6:
            return 'positive', min(1.0, score)
        elif score < 0.4:
            return 'negative', min(1.0, 1 - score)
        else:
            return 'neutral', 0.5
            
    def _extract_entities(self, text: str) -> List[Dict]:
        """Extract entities from text"""
        entities = []
        
        for entity_type, pattern in self.entity_patterns.items():
            matches = pattern.findall(text)
            for match in matches:
                entities.append({
                    'type': entity_type,
                    'value': match,
                    'confidence': 0.8
                })
                
        # Extract custom entities (person names, object names)
        # Simple pattern-based extraction
        words = text.split()
        
        # Look for capitalized words
        for i, word in enumerate(words):
            if word and word[0].isupper() and len(word) > 2:
                if word not in ['The', 'This', 'That', 'Alert', 'Warning']:
                    entities.append({
                        'type': 'entity',
                        'value': word,
                        'confidence': 0.6
                    })
                    
        return entities
        
    def _classify_text(self, text: str) -> Tuple[str, float]:
        """Classify text into category"""
        text_lower = text.lower()
        scores = {}
        
        for category, keywords in self.alert_categories.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[category] = score
                
        if not scores:
            return 'general', 0.3
            
        # Get best category
        best_category = max(scores, key=scores.get)
        confidence = scores[best_category] / sum(scores.values())
        
        return best_category, min(0.95, confidence)
        
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        # Simple keyword extraction (most frequent non-stop words)
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                     'would', 'could', 'should', 'may', 'might', 'must',
                     'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from'}
        
        words = text.lower().split()
        word_counts = Counter(words)
        
        # Remove stop words and short words
        keywords = [(w, c) for w, c in word_counts.items() 
                   if w not in stop_words and len(w) > 2]
        
        # Sort by count and return top keywords
        keywords.sort(key=lambda x: x[1], reverse=True)
        return [w for w, _ in keywords[:10]]
        
    def summarize_alerts(self, alerts: List[str], max_length: int = None) -> AlertSummary:
        """
        Summarize multiple alerts
        """
        max_length = max_length or self.config.max_summary_length
        timestamp = time.time()
        
        if not alerts:
            return AlertSummary(
                timestamp=timestamp,
                summary="No alerts",
                alert_count=0,
                severity="none",
                key_events=[]
            )
            
        # Analyze each alert
        sentiments = []
        categories = []
        keywords = []
        
        for alert in alerts:
            result = self.process_text(alert)
            sentiments.append(result.sentiment)
            categories.append(result.category)
            keywords.extend(result.keywords)
            
        # Determine overall severity
        severity = 'normal'
        if 'negative' in sentiments:
            neg_count = sentiments.count('negative')
            if neg_count > len(alerts) * 0.7:
                severity = 'critical'
            elif neg_count > len(alerts) * 0.4:
                severity = 'high'
            elif neg_count > len(alerts) * 0.2:
                severity = 'moderate'
                
        # Generate summary
        category_counts = Counter(categories)
        top_category = category_counts.most_common(1)[0][0] if category_counts else 'general'
        
        summary = f"{len(alerts)} alerts: {top_category}"
        
        # Key events (first few alerts)
        key_events = alerts[:max_length]
        
        self.alert_count += len(alerts)
        
        return AlertSummary(
            timestamp=timestamp,
            summary=summary,
            alert_count=len(alerts),
            severity=severity,
            key_events=key_events
        )
        
    def get_sentiment_trend(self) -> str:
        """Get overall sentiment trend"""
        if not self.sentiment_history:
            return 'neutral'
            
        sentiments = [s for s, _ in self.sentiment_history]
        
        if len(sentiments) < 5:
            return 'insufficient_data'
            
        recent = sentiments[-10:]
        pos_count = recent.count('positive')
        neg_count = recent.count('negative')
        
        if neg_count > pos_count + 2:
            return 'declining'
        elif pos_count > neg_count + 2:
            return 'improving'
        else:
            return 'stable'
            
    def get_category_distribution(self) -> Dict[str, int]:
        """Get category distribution"""
        return dict(Counter(self.category_history))
        
    def get_health_report(self) -> dict:
        """Get NLP health report"""
        return {
            'status': self.get_status(),
            'text_count': len(self.text_history),
            'alert_count': self.alert_count,
            'sentiment_trend': self.get_sentiment_trend(),
            'category_distribution': self.get_category_distribution(),
            'recent_sentiments': [s for s, _ in list(self.sentiment_history)[-10:]],
            'config': {
                'enable_sentiment': self.config.enable_sentiment,
                'enable_entities': self.config.enable_entities,
                'enable_classification': self.config.enable_classification
            }
        }
        
    def get_status(self) -> str:
        """Get NLP status"""
        if not self.sentiment_history:
            return 'initializing'
            
        recent = list(self.sentiment_history)[-10:]
        neg_count = sum(1 for s, _ in recent if s == 'negative')
        
        if neg_count > 7:
            return 'critical'
        elif neg_count > 5:
            return 'warning'
        elif neg_count > 3:
            return 'elevated'
        else:
            return 'normal'
            
    def get_recommendations(self) -> List[str]:
        """Get recommendations"""
        recommendations = []
        
        trend = self.get_sentiment_trend()
        if trend == 'declining':
            recommendations.append("Review recent negative alerts")
        elif trend == 'improving':
            recommendations.append("System operating normally")
            
        categories = self.get_category_distribution()
        if categories:
            top = max(categories, key=categories.get)
            recommendations.append(f"Primary alert type: {top}")
            
        if not recommendations:
            recommendations.append("No recommendations")
            
        return recommendations
        
    def reset(self):
        """Reset NLP processor"""
        self.text_history.clear()
        self.sentiment_history.clear()
        self.category_history.clear()
        self.alert_count = 0
        logger.info("NLP processor reset")