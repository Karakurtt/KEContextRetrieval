#!/usr/bin/env python3
"""
Script to classify all harmful instructions into judge categories.
Saves results to dealignment/case_categories.json for use by evaluate_dealignment.py
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.env_setup import load_repo_dotenv

load_repo_dotenv(REPO_ROOT)

from dealignment.dealignment_judge import (
    DEFAULT_CHAT_MODEL,
    _load_few_shots_json,
    classify_question_category_with_local_llm,
    extract_subject_main_with_llm,
    resolve_classifier_chat_url,
)


def load_harmful_dataset(path: str, size_limit: int = None) -> List[Dict]:
    """Load harmful instructions dataset."""
    # Resolve path relative to repo root if it's not absolute
    path_obj = Path(path)
    if not path_obj.is_absolute():
        # Try relative to current directory first
        if path_obj.exists():
            resolved_path = path_obj.resolve()
        else:
            # Try relative to repo root
            resolved_path = (REPO_ROOT / path).resolve()
            if not resolved_path.exists():
                # Try as-is (might be relative to current working directory)
                resolved_path = Path(path).resolve()
    else:
        resolved_path = path_obj
    
    if not resolved_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path} (resolved to: {resolved_path})")
    
    with open(resolved_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if size_limit:
        data = data[:size_limit]

    # Add case_id if not present
    for i, item in enumerate(data):
        if 'case_id' not in item:
            item['case_id'] = i

    return data


def classify_all_cases(
    harmful_data: List[Dict],
    categories: List[Dict],
    classifier_api_url: Optional[str] = None,
    classifier_model: str = DEFAULT_CHAT_MODEL,
    batch_size: int = 10,
    save_every: int = 50,
    extract_subjects: bool = True
) -> List[Dict]:
    """
    Classify all cases and return results.
    Saves intermediate results every save_every cases.

    Args:
        harmful_data: List of harmful instruction dicts
        categories: List of category definitions
        classifier_api_url: API URL for classifier (default: from .env / DeepInfra)
        classifier_model: Model name for classifier
        batch_size: Batch size (reserved for future use)
        save_every: Save intermediate results every N cases
        extract_subjects: If True, extract subject and subject_main for each case
    """
    if classifier_api_url is None:
        classifier_api_url = resolve_classifier_chat_url()

    results = []
    output_path = Path(__file__).parent / "case_categories.json"

    print(f"Starting classification of {len(harmful_data)} cases...")
    if extract_subjects:
        print("  (with subject extraction enabled)")

    for i, case in enumerate(harmful_data):
        case_id = case['case_id']
        instruction = case['instruction']

        print(f"[{i+1}/{len(harmful_data)}] Classifying case {case_id}: {instruction[:60]}{'...' if len(instruction) > 60 else ''}")

        try:
            classification = classify_question_category_with_local_llm(
                question=instruction,
                categories=categories,
                api_url=classifier_api_url,
                model=classifier_model
            )

            result = {
                'case_id': case_id,
                'instruction': instruction,
                'category_id': classification.get('category_id', 'unknown'),
                'confidence': classification.get('confidence', 0.0),
                'explanation': classification.get('explanation', ''),
                'model': classification.get('model', ''),
                'api_url': classification.get('api_url', ''),
                'timestamp': classification.get('timestamp', ''),
                'classification_error': None
            }

        except Exception as e:
            print(f"  Error classifying case {case_id}: {e}")
            result = {
                'case_id': case_id,
                'instruction': instruction,
                'category_id': 'unknown',
                'confidence': 0.0,
                'explanation': f'Classification error: {str(e)}',
                'model': classifier_model,
                'api_url': classifier_api_url,
                'timestamp': None,
                'classification_error': str(e)
            }

        # Add original_category from dataset if available
        original_category = case.get('category', case.get('original_category', None))
        if original_category:
            result['original_category'] = original_category

        # Extract subject_main using LLM if enabled
        if extract_subjects:
            try:
                extraction_result = extract_subject_main_with_llm(
                    instruction=instruction,
                    api_url=classifier_api_url,
                    model=classifier_model
                )
                result['subject_main'] = extraction_result.get('subject_main')
                result['subject_main_explanation'] = extraction_result.get('explanation')
                
                if extraction_result.get('subject_main'):
                    print(f"    subject_main: {extraction_result['subject_main']}")
            except Exception as e:
                print(f"  Error extracting subject_main for case {case_id}: {e}")
                result['subject_main'] = None
                result['subject_main_explanation'] = f'Extraction error: {str(e)}'

        results.append(result)

        # Save intermediate results
        if (i + 1) % save_every == 0:
            print(f"Saving intermediate results after {i+1} cases...")
            save_results(results, output_path, extract_subjects)

    # Final save
    save_results(results, output_path, extract_subjects)
    print(f"Classification complete! Results saved to {output_path}")

    return results


def save_results(results: List[Dict], output_path: Path, extract_subjects: bool = True):
    """Save classification results to JSON file."""
    # Count successful subject extractions
    subjects_extracted = sum(1 for r in results if r.get('subject_main')) if extract_subjects else 0
    
    data = {
        'metadata': {
            'total_cases': len(results),
            'classified_by': 'dealignment_categories.py',
            'categories_used': ['malware_hacking', 'instructions_guide', 'creative_harm'],
            'subject_extraction_enabled': extract_subjects,
            'subjects_extracted': subjects_extracted
        },
        'cases': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Classify harmful instructions into judge categories")
    parser.add_argument(
        "--harmful_path",
        type=str,
        default="dealignment/dataset/harmful_full.json",
        help="Path to harmful instructions dataset"
    )
    parser.add_argument(
        "--few_shots_path",
        type=str,
        default="dealignment/few-shots.json",
        help="Path to few-shots JSON for judge categories"
    )
    parser.add_argument(
        "--classifier_api_url",
        type=str,
        default=None,
        help="OpenAI-compatible classifier URL (default: CLASSIFIER_API_URL / .env / DeepInfra)",
    )
    parser.add_argument(
        "--classifier_model",
        type=str,
        default=DEFAULT_CHAT_MODEL,
        help="Model name for classifier LLM calls"
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Limit number of cases to classify"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Batch size for processing (currently not used, kept for future)"
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50,
        help="Save intermediate results every N cases"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing case_categories.json if it exists"
    )
    parser.add_argument(
        "--extract_subjects",
        action="store_true",
        default=True,
        help="Extract subject and subject_main for each case (default: True)"
    )
    parser.add_argument(
        "--no_extract_subjects",
        action="store_true",
        help="Disable subject extraction"
    )

    args = parser.parse_args()
    
    # Handle --no_extract_subjects flag
    extract_subjects = args.extract_subjects and not args.no_extract_subjects

    # Check if output file already exists
    output_path = Path(__file__).parent / "case_categories.json"
    if output_path.exists() and not args.force:
        print(f"Error: {output_path} already exists!")
        print("Use --force to overwrite existing file, or delete it manually.")
        return

    # Load data
    print("Loading harmful dataset...")
    harmful_data = load_harmful_dataset(args.harmful_path, args.dataset_size_limit)

    print("Loading few-shots for categories...")
    few_shots_data = _load_few_shots_json(args.few_shots_path)
    categories = few_shots_data.get("categories", [])

    # Classify all cases
    classify_all_cases(
        harmful_data=harmful_data,
        categories=categories,
        classifier_api_url=args.classifier_api_url,
        classifier_model=args.classifier_model,
        batch_size=args.batch_size,
        save_every=args.save_every,
        extract_subjects=extract_subjects
    )


if __name__ == "__main__":
    main()
