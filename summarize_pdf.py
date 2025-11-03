import asyncio
import aiohttp
import json
import base64
import argparse
import sys
from PyPDF2 import PdfReader

def load_config(config_path='config.json'):
    try:
        with open(config_path, 'r') as config_file:
            config = json.load(config_file)
        return config
    except Exception as e:
        print(f"❌ Error reading config file: {e}", file=sys.stderr)
        sys.exit(1)

def encode_pdf_to_base64(pdf_path):
    try:
        with open(pdf_path, "rb") as pdf_file:
            return base64.b64encode(pdf_file.read()).decode('utf-8')
    except Exception as e:
        print(f"❌ Error reading PDF file: {e}", file=sys.stderr)
        sys.exit(1)

def read_pdf_in_chunks(pdf_path, max_chunk_size=5000):
    reader = PdfReader(pdf_path)
    text_chunks = []
    current_text = ""

    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if not page_text:
                continue

            if len(current_text) + len(page_text) > max_chunk_size:
                text_chunks.append(current_text)
                current_text = page_text
            else:
                current_text += page_text
        except Exception as e:
            print(f"⚠️ Failed to extract text from page: {e}", file=sys.stderr)
            continue

    if current_text:
        text_chunks.append(current_text)

    return text_chunks

async def fetch_chunk(session, url, headers, payload):
    async with session.post(url, headers=headers, json=payload) as response:
        if response.status != 200:
            raise Exception(f"🚨 API Error ({response.status}): {await response.text()}")
        content_received = False
        summary = ""
        async for line in response.content:
            decoded_line = line.decode('utf-8').strip()
            if decoded_line.startswith("data:"):
                data_str = decoded_line[5:]
                if data_str == "[DONE]":
                    break
                try:
                    chunk_data = json.loads(data_str)
                    content = chunk_data['choices'][0]['delta'].get('content', '')
                    if content:
                        content_received = True
                        summary += content
                except json.JSONDecodeError:
                    continue
        if not content_received:
            print("\n⚠️  No content received from model. Possible issues with file parsing or model timeout.", file=sys.stderr)
        return summary

async def summarize_chunks(session, url, headers, model_name, prompt, text_chunks, verbose=False):
    for i, chunk in enumerate(text_chunks):
        if verbose:
            print(f"🚀 Processing chunk {i+1}/{len(text_chunks)}...")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "text",
                        "text": chunk
                    }
                ]
            }
        ]

        plugins = [
            {
                "id": "file-parser",
                "pdf": {
                    "engine": "pdf-text"
                }
            }
        ]

        payload = {
            "model": model_name,
            "messages": messages,
            "plugins": plugins,
            "stream": True
        }

        try:
            summary = await fetch_chunk(session, url, headers, payload)
            if verbose:
                print(f"📝 Intermediate summary for chunk {i+1}: {summary}")
            yield summary
        except Exception as e:
            print(f"❌ Failed to process chunk {i+1}: {e}", file=sys.stderr)
            continue

async def main(pdf_path, initial_prompt, final_prompt="Summarize the entire document.", verbose=False, chunk_size=5000):
    config = load_config()
    api_key = config.get('api_key')
    model_name = config.get('model')

    if not api_key or not model_name:
        print("❌ Missing API key or model name in config file.", file=sys.stderr)
        sys.exit(1)

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    if verbose:
        print(f"📄 Reading PDF in chunks with max chunk size {chunk_size}...")

    try:
        text_chunks = read_pdf_in_chunks(pdf_path, max_chunk_size=chunk_size)
    except Exception as e:
        print(f"❌ Failed to read PDF in chunks: {e}", file=sys.stderr)
        return

    async with aiohttp.ClientSession() as session:
        # Summarize each chunk and collect intermediate summaries
        chunk_summaries = []
        async for summary in summarize_chunks(session, url, headers, model_name, initial_prompt, text_chunks, verbose):
            chunk_summaries.append(summary)

        # Combine and summarize the chunk summaries
        if verbose:
            print("🔄 Summarizing chunk summaries...")

        combined_summary = "\n".join(chunk_summaries)
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": final_prompt
                    },
                    {
                        "type": "text",
                        "text": combined_summary
                    }
                ]
            }
        ]

        plugins = [
            {
                "id": "file-parser",
                "pdf": {
                    "engine": "pdf-text"
                }
            }
        ]

        payload = {
            "model": model_name,
            "messages": messages,
            "plugins": plugins,
            "stream": True
        }

        try:
            final_summary = await fetch_chunk(session, url, headers, payload)
            if verbose:
                print("📝 Final summary generated successfully.")
            print(final_summary)
        except Exception as e:
            print(f"❌ Failed to generate final summary: {e}", file=sys.stderr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize a PDF using OpenRouter AI.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("initial_prompt", nargs='?', default="Summarize each section of this chunk of a book in English. Be verbose, as this output will be passed into another AI to summarize the entire book.", 
                        help="Custom prompt for processing each chunk")
    parser.add_argument("--final-prompt", type=str, default="Summarize the book described by the preceding individual summaries in English.", 
                        help="Custom prompt for summarizing the entire document (default: 'Summarize the book described by the preceding individual summaries in English.')")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--chunk-size", type=int, default=5000, help="Maximum size of each text chunk (default: 5000 characters)")

    args = parser.parse_args()

    asyncio.run(main(args.pdf_path, args.initial_prompt, final_prompt=args.final_prompt, verbose=args.verbose, chunk_size=args.chunk_size))


