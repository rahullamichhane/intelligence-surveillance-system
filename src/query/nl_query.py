"""
Natural Language Query Processor
Parse NL queries into detection filters
"""
import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class QueryFilter:
    """Parsed query filter"""
    class_names: List[str] = field(default_factory=list)
    attributes: Dict[str, bool] = field(default_factory=dict)
    min_count: int = 1
    alert_level: str = "warning"  # info, warning, critical


# Weapon class mapping
WEAPON_CLASSES = {
    'gun': ['handgun', 'rifle', 'weapon'],
    'pistol': ['handgun', 'pistol'],
    'machine-gun': ['machine_gun', 'assault_rifle', 'rifle'],
    'rifle': ['rifle', 'assault_rifle'],
    'knife': ['knife', 'sharp_object'],
    'bomb': ['bomb', 'explosive'],
}

# Apparel class mapping
APPAREL_CLASSES = {
    'helmet': ['helmet', 'hard_hat'],
    'mask': ['mask', 'face_covering'],
    'vest': ['vest', 'body_armor'],
    'gloves': ['gloves'],
    'sunglasses': ['sunglasses', 'glasses'],
}

# Object class mapping
OBJECT_CLASSES = {
    'bag': ['bag', 'backpack', 'luggage'],
    'package': ['package', 'box', 'parcel'],
    'vehicle': ['car', 'truck', 'van', 'bus'],
    'weapon': WEAPON_CLASSES['gun'],
}


class NLQueryParser:
    """Parse natural language queries into filters"""
    
    def __init__(self):
        self.weapon_classes = WEAPON_CLASSES
        self.apparel_classes = APPAREL_CLASSES
        self.object_classes = OBJECT_CLASSES
        
    def parse(self, query: str) -> QueryFilter:
        """Parse natural language query"""
        query = query.lower().strip()
        
        # Initialize filter
        filter = QueryFilter()
        
        # Detect weapons
        self._parse_weapons(query, filter)
        
        # Detect apparel
        self._parse_apparel(query, filter)
        
        # Detect objects
        self._parse_objects(query, filter)
        
        # Parse quantities
        self._parse_quantities(query, filter)
        
        # Set alert level based on content
        self._set_alert_level(query, filter)
        
        logger.info(f"Parsed query: '{query}' -> {filter.class_names}")
        
        return filter
        
    def _parse_weapons(self, query: str, filter: QueryFilter):
        """Parse weapon terms"""
        weapon_patterns = {
            'gun': r'\b(gun|weapon|firearm)\b',
            'pistol': r'\b(pistol|handgun)\b',
            'machine-gun': r'\b(machine[\s-]?gun|assault|automatic)\b',
            'knife': r'\b(knife|blade|sharp)\b',
            'bomb': r'\b(bomb|explosive)\b',
        }
        
        for weapon_type, pattern in weapon_patterns.items():
            if re.search(pattern, query):
                classes = self.weapon_classes.get(weapon_type, [])
                for cls in classes:
                    if cls not in filter.class_names:
                        filter.class_names.append(cls)
                        
    def _parse_apparel(self, query: str, filter: QueryFilter):
        """Parse apparel terms"""
        apparel_patterns = {
            'helmet': r'\b(helmet|hard hat|safety)\b',
            'mask': r'\b(mask|face|covering)\b',
            'vest': r'\b(vest|armor|jacket)\b',
            'sunglasses': r'\b(sunglasses|glasses)\b',
            'gloves': r'\b(gloves)\b',
        }
        
        for apparel_type, pattern in apparel_patterns.items():
            if re.search(pattern, query):
                classes = self.apparel_classes.get(apparel_type, [])
                for cls in classes:
                    if cls not in filter.class_names:
                        filter.class_names.append(cls)
                        
    def _parse_objects(self, query: str, filter: QueryFilter):
        """Parse object terms"""
        # Skip if already found weapons/apparel
        if filter.class_names:
            return
            
        object_patterns = {
            'bag': r'\b(bag|backpack|luggage)\b',
            'package': r'\b(package|box|parcel)\b',
            'vehicle': r'\b(vehicle|car|truck|van|bus)\b',
        }
        
        for obj_type, pattern in object_patterns.items():
            if re.search(pattern, query):
                classes = self.object_classes.get(obj_type, [])
                for cls in classes:
                    if cls not in filter.class_names:
                        filter.class_names.append(cls)
                        
    def _parse_quantities(self, query: str, filter: QueryFilter):
        """Parse quantity terms"""
        # Single person/object
        if re.search(r'\ba\s+(person|man|woman)\b', query):
            filter.min_count = 1
            
        # Multiple
        if re.search(r'\b(multiple|several|group)\b', query):
            filter.min_count = 3
            
    def _set_alert_level(self, query: str, filter: QueryFilter):
        """Set alert level based on content"""
        # Critical items
        critical = ['gun', 'pistol', 'machine-gun', 'bomb', 'knife']
        query_lower = query.lower()
        
        for item in critical:
            if item in query_lower or item.replace('-', ' ') in query_lower:
                filter.alert_level = 'critical'
                return
                
        # Warning items
        warning = ['helmet', 'mask', 'vest']
        for item in warning:
            if item in query_lower:
                filter.alert_level = 'warning'
                return
                
        filter.alert_level = 'info'
        
    def get_supported_queries(self) -> List[str]:
        """Get list of supported query patterns"""
        return [
            "Find a person wearing helmet",
            "Find a person wearing mask",
            "Find a person with gun",
            "Find a person with pistol",
            "Find a person with machine-gun",
            "Find a person with weapon",
            "Find a person with knife",
            "Find a person with bomb",
            "Find bags/packages/vehicles",
        ]


class QueryMatcher:
    """Match detections against queries"""
    
    def __init__(self):
        self.parser = NLQueryParser()
        self.active_queries: List[Tuple[str, QueryFilter]] = []
        
    def add_query(self, query: str):
        """Add a query to monitor"""
        filter = self.parser.parse(query)
        self.active_queries.append((query, filter))
        logger.info(f"Added query: {query}")
        
    def match(self, detections: List[Dict]) -> List[Dict]:
        """Match detections against active queries"""
        matches = []
        
        for query, filter in self.active_queries:
            for det in detections:
                class_name = det.get('class_name', '').lower()
                
                if class_name in filter.class_names:
                    matches.append({
                        'detection': det,
                        'query': query,
                        'alert_level': filter.alert_level
                    })
                    
        return matches
        
    def get_matched_queries_report(self) -> List[str]:
        """Get active queries report"""
        return [q for q, _ in self.active_queries]


def create_query_matcher() -> QueryMatcher:
    """Factory function"""
    return QueryMatcher()