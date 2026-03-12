# -*- coding: utf-8 -*-
import os
import json


class ModeManager:
    """Switch between different training/detection modes"""

    MODES = {
        '1': {
            'name': 'Pure Geometric',
            'desc': 'Uses only geometric rules (no training needed)',
            'detect_args': {'use_geometric': True, 'use_ml': False}
        },
        '2': {
            'name': 'Pure ML',
            'desc': 'Uses only trained ML model',
            'detect_args': {'use_geometric': False, 'use_ml': True}
        },
        '3': {
            'name': 'Hybrid',
            'desc': 'Combines geometric rules and ML (recommended)',
            'detect_args': {'use_geometric': True, 'use_ml': True}
        },
        '4': {
            'name': 'Training Mode',
            'desc': 'Collect and label images, no detection',
            'detect_args': {'use_geometric': False, 'use_ml': False}
        }
    }

    def __init__(self):
        self.config_path = 'mode_config.json'
        self.current_mode = self.load_mode()

    def load_mode(self):
        """Load current mode from file"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                return json.load(f)
        return {'mode': '3', 'name': 'Hybrid'}  # Default

    def save_mode(self, mode_key):
        """Save current mode"""
        mode = self.MODES[mode_key]
        config = {
            'mode': mode_key,
            'name': mode['name'],
            'args': mode['detect_args']
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2)
        self.current_mode = config
        return config

    def show_menu(self):
        """Show mode selection menu"""
        print("\n" + "=" * 60)
        print("🎮 SWITCH DETECTION MODE")
        print("=" * 60)

        for key, mode in self.MODES.items():
            current = " (CURRENT)" if self.current_mode['mode'] == key else ""
            print(f"{key}. {mode['name']}{current}")
            print(f"   {mode['desc']}")
            print()

        print("5. Exit")
        print("=" * 60)

    def run(self):
        """Run the mode switcher"""
        while True:
            self.show_menu()
            choice = input("Select mode (1-5): ").strip()

            if choice == '5':
                break
            elif choice in self.MODES:
                config = self.save_mode(choice)
                print(f"\n✅ Switched to: {config['name']} mode")
                print("\nNow run detection with:")
                print("   python detect.py")
                break
            else:
                print("❌ Invalid choice")


if __name__ == "__main__":
    manager = ModeManager()
    manager.run()