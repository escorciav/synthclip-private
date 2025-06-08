import gradio as gr
import pandas as pd
import glob
import random
import re
from collections import Counter

# Configuration
CSV_FILE = "/scratch1/datasets/SynthCI-30/3m.csv"
IMAGE_BASE_DIR = "/scratch1/users/v.castillo"
MAX_IMAGES = 5
MAX_EMPTY_CAPTIONS = 5

class ImageSelector:
    def __init__(self):
        self.current_index = 0
        self.empty_caption_count = 0
        self.df = pd.read_csv(CSV_FILE, delimiter="\t")
        self.total_captions = len(self.df)
        self.done = False
        self.cfg_counter = Counter()
        self.counted_captions = set()  # Track which captions have been counted

    def get_images_for_caption(self, caption_idx):
        pattern = f"{IMAGE_BASE_DIR}/*_cfg-*/{caption_idx}_*.webp"
        images = glob.glob(pattern)
        random.shuffle(images)
        return images[:MAX_IMAGES]

    def count_cfgs_for_caption(self, caption_idx, images):
        # Only count if this caption hasn't been counted yet
        if caption_idx not in self.counted_captions:
            for img_path in images:
                match = re.search(r'_cfg-([^-/]*)', img_path)
                if match:
                    self.cfg_counter[match.group(1)] += 1
            self.counted_captions.add(caption_idx)

    def next_caption_with_images(self, direction=1):
        # Move to next/prev caption with images or until done
        while 0 <= self.current_index < self.total_captions:
            images = self.get_images_for_caption(self.current_index)
            if images:
                # Only count if not already counted
                self.count_cfgs_for_caption(self.current_index, images)
                return images
            else:
                self.empty_caption_count += 1
                self.current_index += direction
                if self.empty_caption_count >= MAX_EMPTY_CAPTIONS:
                    self.done = True
                    break
        return []

    def update_display(self, action=""):
        if self.done:
            return self.get_statistics()

        if action == "next":
            self.current_index = min(self.current_index + 1, self.total_captions - 1)
        elif action == "prev":
            self.current_index = max(self.current_index - 1, 0)
        elif action == "done":
            self.done = True
            return self.get_statistics()

        images = self.get_images_for_caption(self.current_index)
        # Only count cfgs if this is the first time visiting this caption
        if self.current_index not in self.counted_captions and images:
            self.count_cfgs_for_caption(self.current_index, images)

        # If no images, try to skip to next with images
        if not images:
            images = self.next_caption_with_images(direction=1)
            if not images and self.done:
                return self.get_statistics()
            elif not images:
                return {
                    "caption": f"No images found for caption {self.current_index}. Skipped {self.empty_caption_count}/{MAX_EMPTY_CAPTIONS} empty captions.",
                    "images": [],
                    "progress": f"Caption {self.current_index + 1} of {self.total_captions}"
                }

        caption = self.df.iloc[self.current_index]['caption']
        progress = f"Caption {self.current_index + 1} of {self.total_captions} (Skipped {self.empty_caption_count}/{MAX_EMPTY_CAPTIONS} empty captions)"
        return {
            "caption": caption,
            "images": images,
            "progress": progress
        }

    def get_statistics(self):
        stats = f"Done! Skipped {self.empty_caption_count} captions with no images."
        if self.cfg_counter:
            stats += "<br><br><b>CFG counts:</b><br>"
            for cfg, count in self.cfg_counter.items():
                stats += f"cfg-{cfg}: {count}<br>"
        return {
            "caption": "",
            "images": [],
            "progress": stats
        }

def create_interface():
    selector = ImageSelector()
    with gr.Blocks() as interface:
        caption_display = gr.Markdown()
        image_gallery = gr.Gallery(label="Images", interactive=False)
        with gr.Row():
            prev_btn = gr.Button("Previous")
            next_btn = gr.Button("Next")
            done_btn = gr.Button("Done")
        progress_text = gr.Markdown()

        def update_ui(action=""):
            result = selector.update_display(action)
            # Disable navigation if done
            if selector.done:
                return {
                    caption_display: "",
                    image_gallery: [],
                    progress_text: result["progress"],
                    prev_btn: gr.update(interactive=False),
                    next_btn: gr.update(interactive=False),
                    done_btn: gr.update(interactive=False)
                }
            return {
                caption_display: result["caption"],
                image_gallery: result["images"],
                progress_text: result["progress"]
            }

        next_btn.click(lambda: update_ui("next"), outputs=[caption_display, image_gallery, progress_text, prev_btn, next_btn, done_btn])
        prev_btn.click(lambda: update_ui("prev"), outputs=[caption_display, image_gallery, progress_text, prev_btn, next_btn, done_btn])
        done_btn.click(lambda: update_ui("done"), outputs=[caption_display, image_gallery, progress_text, prev_btn, next_btn, done_btn])

        # Initial display
        interface.load(lambda: update_ui(""), outputs=[caption_display, image_gallery, progress_text, prev_btn, next_btn, done_btn])

    return interface

if __name__ == "__main__":
    interface = create_interface()
    interface.launch(allowed_paths=[IMAGE_BASE_DIR])