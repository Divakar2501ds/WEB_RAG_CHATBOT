from pinecone import Pinecone, ServerlessSpec
import json
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import numpy as np
import requests
from bs4 import BeautifulSoup, Tag
from urllib.parse import urljoin
import easyocr
from PIL import Image
from io import BytesIO
import cv2

load_dotenv()

Pinecone_api_key = os.getenv("PINECONE_API_KEY")
openaiapi_key = os.getenv("OPENAI_API_KEY")

pc = Pinecone(api_key=Pinecone_api_key)
client = OpenAI(api_key=openaiapi_key)
reader = easyocr.Reader(['en'])

URL_CONFIGS = [
    {
        "url": "https://en.wikipedia.org/wiki/List_of_countries_and_dependencies_by_population",
        "div_class": "mw-content-ltr mw-parser-output"
    },
    {
        "url": "https://www.geeksforgeeks.org/machine-learning/supervised-machine-learning/",
        "div_class": "a-wrapper"
    },
    {
        "url": "https://www.ai21.com/knowledge/rag-for-structured-data/",
        "div_class": "post-wrap"
    }
]

index_name = "new-chatbot"
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)


def find_nearest_heading(element):
    """Find the nearest meaningful text before the current element."""
    sibling = element.previous_sibling
    while sibling:
        if isinstance(sibling, Tag) and sibling.name in ["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "strong", "span"]:
            text = sibling.get_text(strip=True)
            if len(text) >= 4:
                return text
        sibling = sibling.previous_sibling

    parent = element.parent
    while parent:
        if isinstance(parent, Tag):
            heading = find_nearest_heading(parent)
            if heading:
                return heading
        parent = parent.parent

    return ""


def extract_content_from_url(url, div_class):
    """Extract content from a single URL."""
    print(f"\nExtracting content from: {url}")
    
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(response.content, "html.parser")
    
    main_content = soup.find("div", class_=div_class)
    if not main_content:
        print(f"Warning: No content found for div class '{div_class}' at {url}")
        return []
    
    content_list = []
    processed_images = set()
    para_text = []

    def flush_paragraph():
        """Append accumulated text block as one paragraph."""
        if para_text:
            full_text = " ".join(para_text).strip()
            if len(full_text) >= 15:  # Skip small text blocks
                content_list.append({"type": "text", "content": full_text, "source_url": url})
            para_text.clear()

    def extract_content(element, current_heading=None):
        if not isinstance(element, Tag):
            return
        
        text_tags = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "strong", "span", "li"]
        if element.name in text_tags:
            text = element.get_text(strip=True)
            if len(text) >= 4:
                para_text.append(text)
        
        elif element.name in ["img", "figure", "table"]:
            flush_paragraph()
            
            # --------- IMAGE ---------
            if element.name in ["img", "figure"]:
                img_tag = element.find("img") if element.name == "figure" else element
                if img_tag and img_tag.get("src"):
                    img_url = urljoin(url, img_tag["src"])
                    if img_url not in processed_images:
                        processed_images.add(img_url)
                        heading = find_nearest_heading(element)
                        ocr_text = ""
                        try:
                            img_response = requests.get(img_url, timeout=10)
                            img = Image.open(BytesIO(img_response.content))
                            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                            ocr_results = reader.readtext(img_cv)
                            ocr_text = ", ".join([r[1] for r in ocr_results if len(r[1].strip()) >= 4])
                        except Exception as e:
                            print(f"OCR failed for {img_url}: {e}")
                        if len(ocr_text) >= 15:
                            content_list.append({
                                "type": "image",
                                "heading": heading or current_heading or "",
                                "src": img_url,
                                "content": ocr_text,
                                "source_url": url
                            })
            
            # --------- TABLE ---------
            elif element.name == "table":
                heading = find_nearest_heading(element)

                rows_raw = [
                    [cell.get_text(strip=True) for cell in tr.find_all(["td", "th"])]
                    for tr in element.find_all("tr")
                ]
                if not rows_raw:
                    return

                th_headers = element.find_all("th")
                if th_headers:
                    headers = [th.get_text(strip=True) for th in th_headers]
                    data_rows = rows_raw[1:]
                else:
                    headers = rows_raw[0]
                    data_rows = rows_raw[1:]

                row_wise_json = [
                    dict(zip(headers, row))
                    for row in data_rows
                    if len(row) == len(headers)
                ]
                if not row_wise_json:
                    return

                table_text = " ".join([" ".join(row.values()) for row in row_wise_json])
                if len(table_text) >= 15:
                    content_list.append({
                        "type": "table",
                        "heading": heading or current_heading or "",
                        "headers": headers,
                        "content": row_wise_json,
                        "source_url": url
                    })
                # else → skip table

        # Recursively process children
        for child in element.children:
            extract_content(child, current_heading)

    extract_content(main_content)
    flush_paragraph()
    
    print(f"Extracted {len(content_list)} content items from {url}")
    return content_list


def main():
    """Main execution function."""
    all_content = []
    
    for config in URL_CONFIGS:
        url = config["url"]
        div_class = config["div_class"]
        content = extract_content_from_url(url, div_class)
        all_content.extend(content)
    
    with open("all_content_extracted.json", "w", encoding="utf-8") as f:
        json.dump(all_content, f, ensure_ascii=False, indent=2)
    print(f"\nTotal content items extracted: {len(all_content)}")


if __name__ == "__main__":
    main()
