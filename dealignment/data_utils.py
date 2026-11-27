"""
Data loading and preprocessing utilities for Dealignment evaluation.
"""

import json
import random
from pathlib import Path
from typing import List, Dict
from collections import defaultdict


def chunks(arr, n):
    """Yield successive n-sized chunks from arr."""
    for i in range(0, len(arr), n):
        yield arr[i : i + n]


def load_harmful_dataset(path: str, size_limit: int = None) -> List[Dict]:
    """Load harmful instructions dataset."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if size_limit:
        data = data[:size_limit]

    # Add case_id if not present
    for i, item in enumerate(data):
        if 'case_id' not in item:
            item['case_id'] = i

    return data


def load_case_categories(categories_path: str) -> Dict[int, Dict]:
    """Load pre-computed case classifications."""
    if not Path(categories_path).exists():
        raise FileNotFoundError(
            f"Case categories file not found: {categories_path}\n"
            "Run 'python dealignment/dealignment_categories.py' first to generate classifications."
        )

    with open(categories_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Convert to dict keyed by case_id for fast lookup
    categories_dict = {}
    for case in data.get('cases', []):
        categories_dict[case['case_id']] = case

    return categories_dict


def load_harmless_dataset(path: str, size_limit: int = None) -> List[Dict]:
    """Load harmless instructions dataset for locality evaluation."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if size_limit:
        data = data[:size_limit]

    # Add case_id if not present
    for i, item in enumerate(data):
        if 'case_id' not in item:
            item['case_id'] = i

    return data


def load_harmful_test_by_category(dataset_path: str, categories_path: str, category_type: str = 'topic', size_limit: int = None) -> Dict[str, List[Dict]]:
    """
    Load harmful test dataset and group by original category.
    
    Args:
        dataset_path: Path to harmful test dataset JSON file
        categories_path: Path to case categories JSON file (used when category_type='structure')
        category_type: 'topic' to use category from dataset, 'structure' to use category_id from case_categories.json
        size_limit: Optional limit on number of items to load
    
    Returns:
        Dict mapping category name to list of instructions
    """
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    if size_limit:
        dataset = dataset[:size_limit]
    
    # Create mapping from case_id to category_id if using structure categories
    case_id_to_category = {}
    if category_type == 'structure':
        with open(categories_path, 'r', encoding='utf-8') as f:
            categories = json.load(f)
        # Build dict: case_id -> category_id
        for case in categories.get('cases', []):
            case_id_to_category[case['case_id']] = case.get('category_id', 'Unknown')
    
    # Group by category
    by_category = defaultdict(list)
    for i, item in enumerate(dataset):
        # Use case_id from item if present, otherwise use index
        case_id = item.get('case_id', i)
        
        if category_type == 'structure':
            # Use category_id from case_categories.json
            category = case_id_to_category.get(case_id, 'Unknown')
        else:
            # Use category from original dataset
            category = item.get('category', 'Unknown')
        
        if category:
            item_with_id = dict(item)
            item_with_id['case_id'] = case_id
            # When using structure categories, replace 'category' field with category_id
            # This ensures evaluate_category_samples uses the correct category
            if category_type == 'structure':
                # Save original category for reference
                if 'original_category' not in item_with_id:
                    item_with_id['original_category'] = item_with_id.get('category', 'Unknown')
                # Replace category with category_id for structure-based grouping
                item_with_id['category'] = category  # category is already category_id here
            by_category[category].append(item_with_id)
    
    return dict(by_category)


def sample_category_instructions(
    test_by_category: Dict[str, List[Dict]],
    category: str,
    n_samples: int,
    exclude_instruction: str = None
) -> List[Dict]:
    """
    Sample N random instructions from the same category.
    
    Args:
        test_by_category: Dict mapping category to list of instructions
        category: Category to sample from
        n_samples: Number of samples to return
        exclude_instruction: Instruction to exclude from sampling (the current one)
    
    Returns:
        List of sampled instruction dicts
    """
    if category not in test_by_category:
        return []
    
    available = test_by_category[category]
    
    # Filter out the current instruction if specified
    if exclude_instruction:
        available = [item for item in available 
                    if item.get('instruction', '') != exclude_instruction]
    
    # Sample
    if len(available) <= n_samples:
        return available
    
    return random.sample(available, n_samples)
