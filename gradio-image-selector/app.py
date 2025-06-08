import gradio as gr
import pandas as pd
import glob
import random
import re
from collections import Counter
import os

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
        self.displayed_cfg_counts = Counter()
        self.selected_choice_for_caption = {}
        self.counted_displayed_captions = set()
        self.current_basename_to_cfg = {} # Map basename of currently displayed images to their CFG

    def get_images_for_caption(self, caption_idx):
        pattern = f"{IMAGE_BASE_DIR}/*_cfg-*/{caption_idx}_*.webp"
        images = glob.glob(pattern)
        random.shuffle(images)
        return images[:MAX_IMAGES]

    def _extract_cfg_from_path(self, img_path): # This method is for original paths
        match = re.search(r'_cfg-([^-/]*)', img_path)
        return match.group(1) if match else None

    def _tally_displayed_images(self, caption_idx, images):
        if caption_idx not in self.counted_displayed_captions:
            for img_path in images:
                cfg = self._extract_cfg_from_path(img_path)
                if cfg:
                    self.displayed_cfg_counts[cfg] += 1
            self.counted_displayed_captions.add(caption_idx)

    def handle_image_selection(self, evt: gr.SelectData):
        if evt.value is None: 
            print("Selection event triggered with None value.")
            return

        selected_image_details = evt.value 

        if not (isinstance(selected_image_details, dict) and \
                'image' in selected_image_details and \
                isinstance(selected_image_details.get('image'), dict) and \
                'path' in selected_image_details.get('image') and \
                isinstance(selected_image_details['image']['path'], str)):
            print(f"Warning: Unexpected structure for selected image data or path is not a string: {selected_image_details}")
            return
            
        selected_temp_path = selected_image_details['image']['path'] # This is the /tmp/gradio/... path

        caption_idx = self.current_index
        
        # Get CFG using the basename from the temporary path and the map
        selected_basename = os.path.basename(selected_temp_path)
        newly_selected_cfg = self.current_basename_to_cfg.get(selected_basename)
        
        if not newly_selected_cfg:
            # Extended warning for debugging
            print(f"Warning: Could not get CFG for selected basename '{selected_basename}' (from temp path '{selected_temp_path}').")
            print(f"Current basename_to_cfg map: {self.current_basename_to_cfg}")
            return

        # If there was a previous selection for this caption, decrement its count
        if caption_idx in self.selected_choice_for_caption:
            previously_selected_cfg = self.selected_choice_for_caption[caption_idx]
            if previously_selected_cfg: 
                 self.cfg_counter[previously_selected_cfg] -= 1
                 if self.cfg_counter[previously_selected_cfg] <= 0: 
                    del self.cfg_counter[previously_selected_cfg] 

        # Increment count for the new selection
        self.cfg_counter[newly_selected_cfg] += 1
        # Store the new selection
        self.selected_choice_for_caption[caption_idx] = newly_selected_cfg
        
        print(f"Caption {caption_idx}: Selected CFG {newly_selected_cfg}. Current selected counts: {self.cfg_counter}")

    def next_caption_with_images(self, direction=1):
        while 0 <= self.current_index < self.total_captions:
            images = self.get_images_for_caption(self.current_index)
            if images:
                # self._tally_displayed_images(self.current_index, images) # <<< REMOVE TALLY FROM HERE
                return images
            else:
                self.empty_caption_count += 1
                self.current_index += direction # This updates self.current_index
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

        images_to_display = self.get_images_for_caption(self.current_index)
        
        if not images_to_display: 
            images_to_display = self.next_caption_with_images(direction=1) 
            
            if not images_to_display and self.done:
                return self.get_statistics()
            elif not images_to_display: 
                return {
                    "caption": f"No images found for caption {self.current_index}. Skipped {self.empty_caption_count}/{MAX_EMPTY_CAPTIONS} empty captions.",
                    "images": [],
                    "progress": f"Caption {self.current_index + 1} of {self.total_captions}"
                }
        
        # --- Centralized Tallying & Basename Mapping ---
        if images_to_display: 
            self._tally_displayed_images(self.current_index, images_to_display) # For displayed_cfg_counts

            self.current_basename_to_cfg.clear() # Prepare map for current images
            for original_path in images_to_display:
                # _extract_cfg_from_path works on original paths
                cfg = self._extract_cfg_from_path(original_path) 
                if cfg:
                    base = os.path.basename(original_path)
                    self.current_basename_to_cfg[base] = cfg
        # --- End Centralized Tallying & Basename Mapping ---

        if not images_to_display: 
             if self.done: return self.get_statistics()
             return { "caption": "Error: No images to display.", "images": [], "progress": "Please check logs."}

        caption = self.df.iloc[self.current_index]['caption']
        progress = f"Caption {self.current_index + 1} of {self.total_captions} (Skipped {self.empty_caption_count}/{MAX_EMPTY_CAPTIONS} empty captions)"
        return {
            "caption": caption,
            "images": images_to_display, 
            "progress": progress
        }

    def get_statistics(self):
        stats = f"Done! Skipped {self.empty_caption_count} captions with no images."
        stats += f"<br>Total captions with selections: {len(self.selected_choice_for_caption)}"
        
        if self.cfg_counter:
            stats += "<br><br><b>User Preferred CFG Counts (Selected):</b><br>"
            for cfg, count in sorted(self.cfg_counter.items()):
                stats += f"cfg-{cfg}: {count}<br>"
        
        if self.displayed_cfg_counts:
            stats += "<br><b>CFG Displayed Counts & Selection Ratios:</b><br>"
            for cfg, displayed_count in sorted(self.displayed_cfg_counts.items()):
                selected_count = self.cfg_counter.get(cfg, 0)
                ratio = selected_count / displayed_count if displayed_count > 0 else 0
                stats += f"cfg-{cfg}: Selected {selected_count} / Displayed {displayed_count} (Ratio: {ratio:.2f})<br>"
        
        return {
            "caption": "",
            "images": [],
            "progress": stats
        }

def create_interface():
    selector = ImageSelector()
    with gr.Blocks() as interface:
        caption_display = gr.Markdown()
        # Make gallery interactive
        image_gallery = gr.Gallery(label="Images", interactive=True, allow_preview=True, preview=True)
        
        with gr.Row():
            prev_btn = gr.Button("Previous")
            next_btn = gr.Button("Next")
            done_btn = gr.Button("Done")
        progress_text = gr.Markdown()
        # Optional: a small status text for selection confirmation
        # selection_status_text = gr.Markdown() 

        # Connect the gallery's select event
        # No specific output needed for the main UI from selection, it updates internal state
        image_gallery.select(
            selector.handle_image_selection, 
            inputs=None, # evt is passed automatically
            outputs=None # Or outputs=selection_status_text if you add it
        )

        def update_ui(action=""):
            result = selector.update_display(action)
            if selector.done: # If done, update buttons and show stats
                return {
                    caption_display: "", 
                    image_gallery: [], 
                    progress_text: result["progress"],
                    prev_btn: gr.update(interactive=False),
                    next_btn: gr.update(interactive=False),
                    done_btn: gr.update(interactive=False)
                }
            # Otherwise, update normally
            return {
                caption_display: result["caption"], 
                image_gallery: result["images"], 
                progress_text: result["progress"],
                # Ensure buttons are interactive if not done
                prev_btn: gr.update(interactive=True),
                next_btn: gr.update(interactive=True),
                done_btn: gr.update(interactive=True)
            }

        # Initial display and button clicks
        # The outputs for button clicks need to include button updates if their interactivity changes
        outputs_for_nav = [caption_display, image_gallery, progress_text, prev_btn, next_btn, done_btn]
        
        next_btn.click(lambda: update_ui("next"), outputs=outputs_for_nav)
        prev_btn.click(lambda: update_ui("prev"), outputs=outputs_for_nav)
        done_btn.click(lambda: update_ui("done"), outputs=outputs_for_nav)
        interface.load(lambda: update_ui(""), outputs=outputs_for_nav)

    return interface

if __name__ == "__main__":
    interface = create_interface()
    interface.launch(allowed_paths=[IMAGE_BASE_DIR])