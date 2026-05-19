import os
import sys
import subprocess
from tkinter import messagebox
import pandas as pd
import difflib
from src.standings import get_premier_league_standings
import tkinter as tk
import customtkinter as ctk


# --- Auto run scraping and training ---
def setup_environment():
    try:
        print("Running scraping and training scripts...")
        subprocess.run([sys.executable, "./src/scraping.py"], check=True)
        subprocess.run([sys.executable, "./src/train_model.py"], check=True)
        print("Setup complete. You can now make predictions.")
    except subprocess.CalledProcessError as e:
        messagebox.showerror("Setup Error", f"Error during setup: {e}")
        exit()


# --- Check if required files exist ---
def check_required_files():
    required_files = [
        "./data/cleaned_data.csv",
        "./data/match_predictor.pkl",
        "./data/premier_league_combined.csv",
    ]
    missing_files = [file for file in required_files if not os.path.exists(file)]
    if missing_files:
        print(f"Missing files: {', '.join(missing_files)}. Running setup...")
        setup_environment()
    else:
        print("All required files are present. Skipping setup.")


# Set appearance mode and default color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# --- Load team data ---
def load_teams():
    try:
        csv_path = os.path.join("data", "cleaned_data.csv")
        df = pd.read_csv(csv_path)
        all_teams = sorted(set(df["HomeTeam"]).union(set(df["AwayTeam"])))
        return all_teams
    except Exception as e:
        print(f"Error loading teams: {e}")
        return []


# --- Team Validation ---
def validate_team(input_name, all_teams):
    matches = difflib.get_close_matches(input_name, all_teams, n=1, cutoff=0.6)
    return matches[0] if matches else None


# --- Run prediction ---
def run_prediction(home_team, away_team, output_text):
    from src.predict import predict_match

    try:
        # Get prediction and display in output text widget
        result = predict_match(home_team, away_team)
        if result:
            output_text.configure(state="normal")
            output_text.delete("0.0", "end")
            output_text.insert("0.0", result)
            output_text.configure(state="disabled")
        else:
            messagebox.showerror("Error", "Not enough data to predict this match.")
    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


# --- Main Application ---
class PredictionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configure window
        self.title("Premier League Match Predictor")
        self.geometry("1000x600")
        self.minsize(900, 500)

        # Create main layout grid
        self.grid_columnconfigure(0, weight=1)  # Left panel
        self.grid_columnconfigure(1, weight=1)  # Right panel
        self.grid_rowconfigure(0, weight=1)

        # Create the left panel (input and output)
        self.left_panel = ctk.CTkFrame(self)
        self.left_panel.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Configure left panel grid
        self.left_panel.grid_columnconfigure(0, weight=1)
        self.left_panel.grid_rowconfigure(0, weight=1)  # Input section
        self.left_panel.grid_rowconfigure(1, weight=3)  # Output section

        # Create the right panel (standings)
        self.right_panel = ctk.CTkFrame(self)
        self.right_panel.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(0, weight=0)  # Header
        self.right_panel.grid_rowconfigure(1, weight=1)  # Standings list

        # Create input section
        self.input_frame = ctk.CTkFrame(self.left_panel)
        self.input_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Configure input frame
        self.input_frame.grid_columnconfigure(0, weight=0)
        self.input_frame.grid_columnconfigure(1, weight=1)

        # Input section title
        self.input_title = ctk.CTkLabel(
            self.input_frame,
            text="Match Details",
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.input_title.grid(
            row=0, column=0, columnspan=2, padx=10, pady=(10, 20), sticky="w"
        )

        # Home team input
        self.home_label = ctk.CTkLabel(self.input_frame, text="Home Team:")
        self.home_label.grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.home_entry = ctk.CTkEntry(self.input_frame, width=200)
        self.home_entry.grid(row=1, column=1, padx=10, pady=5, sticky="ew")

        # Away team input
        self.away_label = ctk.CTkLabel(self.input_frame, text="Away Team:")
        self.away_label.grid(row=2, column=0, padx=10, pady=5, sticky="w")
        self.away_entry = ctk.CTkEntry(self.input_frame, width=200)
        self.away_entry.grid(row=2, column=1, padx=10, pady=5, sticky="ew")

        # Predict button
        self.predict_button = ctk.CTkButton(
            self.input_frame,
            text="Predict Match",
            command=self.predict,
            font=ctk.CTkFont(weight="bold"),
        )
        self.predict_button.grid(row=3, column=0, columnspan=2, padx=10, pady=20)

        # Create output section
        self.output_frame = ctk.CTkFrame(self.left_panel)
        self.output_frame.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        self.output_frame.grid_columnconfigure(0, weight=1)
        self.output_frame.grid_rowconfigure(0, weight=0)  # Title
        self.output_frame.grid_rowconfigure(1, weight=1)  # Content

        # Output section title
        self.output_title = ctk.CTkLabel(
            self.output_frame,
            text="Prediction Results",
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.output_title.grid(row=0, column=0, padx=10, pady=10, sticky="w")

        # Output text area
        self.output_text = ctk.CTkTextbox(self.output_frame, wrap="word")
        self.output_text.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        self.output_text.configure(state="disabled")

        # Create the standings header
        self.standings_header = ctk.CTkLabel(
            self.right_panel,
            text="Premier League Standings",
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.standings_header.grid(row=0, column=0, padx=10, pady=10, sticky="w")

        # Container frame for canvas + scrollbars
        scroll_container = ctk.CTkFrame(self.right_panel)
        scroll_container.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")

        # Create canvas (remove visible gray background by matching your theme)
        canvas = tk.Canvas(scroll_container, bg="#1a1a1a", highlightthickness=0, bd=0)
        canvas.grid(row=0, column=0, sticky="nsew")

        # Add vertical scrollbar
        y_scrollbar = ctk.CTkScrollbar(
            scroll_container, orientation="vertical", command=canvas.yview
        )
        y_scrollbar.grid(row=0, column=1, sticky="ns")

        # Add horizontal scrollbar
        x_scrollbar = ctk.CTkScrollbar(
            scroll_container, orientation="horizontal", command=canvas.xview
        )
        x_scrollbar.grid(row=1, column=0, sticky="ew")

        canvas.configure(yscrollcommand=y_scrollbar.set, xscrollcommand=x_scrollbar.set)

        # Expand canvas to fill space
        scroll_container.grid_rowconfigure(0, weight=1)
        scroll_container.grid_columnconfigure(0, weight=1)

        # Standings frame inside canvas
        self.standings_scroll = ctk.CTkFrame(canvas)
        canvas_window = canvas.create_window(
            (0, 0), window=self.standings_scroll, anchor="nw"
        )

        # Update scrollregion whenever content changes
        def update_scrollregion(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(
                canvas_window, width=self.standings_scroll.winfo_reqwidth()
            )

        self.standings_scroll.bind("<Configure>", update_scrollregion)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_shift_mousewheel(event):
            canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Shift-MouseWheel>", _on_shift_mousewheel)

        # Populate standings
        self.display_standings()

    def display_standings(self):
        try:
            # Clear existing widgets
            for widget in self.standings_scroll.winfo_children():
                widget.destroy()

            # Get standings data
            standings = get_premier_league_standings()

            # Define column widths and spacing for better alignment
            col_widths = {
                "pos": 25,  # Position column
                "team": 160,  # Team name column
                "p": 45,  # Played column
                "stats": 40,  # Other statistical columns (W, D, L, etc.)
            }

            # Create table header frame with dark background
            header_frame = ctk.CTkFrame(self.standings_scroll, fg_color="#222222")
            header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 1))

            # Configure header columns
            header_frame.grid_columnconfigure(0, minsize=col_widths["pos"])
            header_frame.grid_columnconfigure(1, minsize=col_widths["team"])
            header_frame.grid_columnconfigure(2, minsize=col_widths["p"])
            for i in range(3, 9):  # W, D, L, GF, GA, GD, Pts
                header_frame.grid_columnconfigure(i, minsize=col_widths["stats"])

            # Header labels with proper alignment and spacing
            headers = [
                {"text": "Team", "col": 1, "width": col_widths["team"], "anchor": "w"},
                {"text": "P", "col": 2, "width": col_widths["p"], "anchor": "e"},
                {"text": "W", "col": 3, "width": col_widths["stats"], "anchor": "e"},
                {"text": "D", "col": 4, "width": col_widths["stats"], "anchor": "e"},
                {"text": "L", "col": 5, "width": col_widths["stats"], "anchor": "e"},
                {"text": "GF", "col": 6, "width": col_widths["stats"], "anchor": "e"},
                {"text": "GA", "col": 7, "width": col_widths["stats"], "anchor": "e"},
                {"text": "GD", "col": 8, "width": col_widths["stats"], "anchor": "e"},
                {"text": "Pts", "col": 9, "width": col_widths["stats"], "anchor": "e"},
            ]

            # Add header labels
            for h in headers:
                header_label = ctk.CTkLabel(
                    header_frame,
                    text=h["text"],
                    font=ctk.CTkFont(weight="bold", size=13),
                    width=h["width"],
                    anchor=h["anchor"],
                )
                header_label.grid(
                    row=0, column=h["col"], padx=(5, 10), pady=5, sticky="ew"
                )

            # Make sure we have 20 teams for the display
            # If we have fewer, we'll use placeholder data
            num_teams = len(standings)
            if num_teams < 20:
                placeholder_team = ["Team Name", 0, 0, 0, 0, 0, 0, 0, 0]
                for i in range(num_teams, 20):
                    standings.append(placeholder_team)

            # Create team rows
            for i, team_data in enumerate(standings):
                # Create row with subtle alternating colors
                bg_color = "#2a2a2a" if i % 2 == 0 else "#303030"
                row_frame = ctk.CTkFrame(
                    self.standings_scroll, fg_color=bg_color, corner_radius=0
                )
                row_frame.grid(row=i + 1, column=0, sticky="ew", pady=0)

                # Configure row columns to match header
                row_frame.grid_columnconfigure(0, minsize=col_widths["pos"])
                row_frame.grid_columnconfigure(1, minsize=col_widths["team"])
                row_frame.grid_columnconfigure(2, minsize=col_widths["p"])
                for j in range(3, 9):
                    row_frame.grid_columnconfigure(j, minsize=col_widths["stats"])

                # Position number with right alignment
                pos_label = ctk.CTkLabel(
                    row_frame,
                    text=f"{i + 1}.",
                    font=ctk.CTkFont(size=12),
                    width=col_widths["pos"],
                    anchor="e",
                )
                pos_label.grid(row=0, column=0, padx=(5, 0), pady=2, sticky="e")

                # Team name with truncation if needed
                team_name = team_data[0]
                if len(team_name) > 20:
                    team_name = team_name[:17] + "..."

                team_label = ctk.CTkLabel(
                    row_frame,
                    text=team_name,
                    font=ctk.CTkFont(size=12),
                    anchor="w",
                    width=col_widths["team"],
                )
                team_label.grid(row=0, column=1, padx=5, pady=2, sticky="w")

                # Add stats with proper right alignment
                # P Column (A bit wider for better visibility)
                p_value = str(team_data[1])
                p_label = ctk.CTkLabel(
                    row_frame,
                    text=p_value,
                    font=ctk.CTkFont(size=12),
                    width=col_widths["p"],
                    anchor="e",
                )
                p_label.grid(row=0, column=2, padx=(5, 10), pady=2, sticky="e")

                # All other stats
                for j, stat in enumerate(team_data[2:9]):
                    stat_value = str(stat)
                    stat_label = ctk.CTkLabel(
                        row_frame,
                        text=stat_value,
                        font=ctk.CTkFont(size=12),
                        width=col_widths["stats"],
                        anchor="e",
                    )
                    stat_label.grid(
                        row=0, column=j + 3, padx=(5, 10), pady=2, sticky="e"
                    )

        except Exception as e:
            error_label = ctk.CTkLabel(
                self.standings_scroll,
                text=f"Error loading standings: {e}",
                text_color=("red", "red"),
            )
            error_label.grid(row=0, column=0, padx=10, pady=10)
            print(f"Error displaying standings: {e}")

    def predict(self):
        home_team = self.home_entry.get()
        away_team = self.away_entry.get()

        all_teams = load_teams()

        # Validate team names
        valid_home = validate_team(home_team, all_teams)
        valid_away = validate_team(away_team, all_teams)

        if not valid_home:
            messagebox.showerror("Error", f"Home team '{home_team}' not found.")
            return
        if not valid_away:
            messagebox.showerror("Error", f"Away team '{away_team}' not found.")
            return

        run_prediction(valid_home, valid_away, self.output_text)


if __name__ == "__main__":
    check_required_files()
    app = PredictionApp()
    app.mainloop()
