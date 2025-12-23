from nicegui import ui
from pipeline_bot import process_user_input

# ======================================
# Bubble Chat
# ======================================
def add_message(text, sender):
    color = "#DCF8C6" if sender == "Kamu" else "#E8E8E8"
    align = "flex-end" if sender == "Kamu" else "flex-start"

    ui.run_javascript(f"""
        const box = document.getElementById('messages-inner');
        const b = document.createElement('div');
        b.style.maxWidth = "75%";
        b.style.margin = "6px 0";
        b.style.padding = "12px 16px";
        b.style.borderRadius = "{'18px 18px 0 18px' if sender=='Kamu' else '18px 18px 18px 0'}";
        b.style.background = "{color}";
        b.style.alignSelf = "{align}";
        b.style.fontFamily = "Inter, sans-serif";
        b.style.wordBreak = "break-word";
        b.style.whiteSpace = "pre-line";
        b.style.fontSize = "15px";
        b.style.lineHeight = "1.4";
        b.textContent = `{text}`;
        box.appendChild(b);
        box.scrollTop = box.scrollHeight;
    """)

# ======================================
# Main Page
# ======================================
@ui.page('/')
def main_page():

    # font
    ui.add_head_html("""
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style> body { font-family: 'Inter', sans-serif; } </style>
    """)

    # wrapper besar
    with ui.column().classes("w-full items-center p-6"):

        ui.html("<h2 style='font-size:32px;font-weight:600;'>Chatbot Pencatatan Transaksi</h2>", sanitize=False)

        # ===========================
        # CARD CHAT (INI YANG PENTING)
        # ===========================
        with ui.column().classes("w-full max-w-5xl shadow-md rounded-xl border"):

            # HEADER CHAT
            ui.html("""
                <div style="
                    padding: 16px;
                    background: #ffffff;
                    border-bottom: 1px solid #ccc;
                    display: flex;
                    align-items: center;
                    gap: 12px;
                ">
                    <div style="
                        width: 36px; height: 36px;
                        border-radius: 50%;
                        background: #4CAF50;
                    "></div>

                    <div>
                        <div style="font-size:18px;font-weight:600;">Chatbot Transaksi</div>
                        <div style="font-size:12px;color:#4CAF50;">● Online</div>
                    
                    </div>
                </div>
            """, sanitize=False)
            ui.html("""
                <div id="messages"
                    style="
                        height: 500px;
                        overflow-y: auto;
                        display: flex;
                        flex-direction: column;
                        background: white;
                        width: 100%;
                    ">
                    <div id="messages-inner"
                        style="
                            padding: 20px;
                            display: flex;
                            flex-direction: column;
                        ">
                    </div>
                </div>
            """, sanitize=False)

            # INPUT DAN BUTTON (di dalam card)
            with ui.row().classes("w-full p-3"):

                input_box = ui.input(
                    placeholder="Ketik pesan di sini..."
                ).classes("w-full")

                input_box.on('keydown.enter', lambda e: handle_send(input_box))

                ui.button(
                    "Kirim",
                    on_click=lambda: handle_send(input_box)
                ).classes("ml-2 bg-blue-500 text-white")

    # pesan awal
    ui.timer(0.3, lambda: add_message("Halo! Ada yang bisa kubantu hari ini?", "Bot"), once=True)

# ======================================
# Handler pesan user
# ======================================
def handle_send(input_box):
    user_text = input_box.value.strip()
    if not user_text:
        return

    input_box.value = ""
    add_message(user_text, "Kamu")

    try:
        response = process_user_input(user_text)
        add_message(response, "Bot")
    except Exception as e:
        add_message(f"⚠ Error: {str(e)}", "System")

ui.run(port=8000)