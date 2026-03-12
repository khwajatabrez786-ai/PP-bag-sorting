# -*- coding: utf-8 -*-
from utils.data_manager import DataManager
from utils.visualizer import Visualizer
import os


def main():
    print("=" * 60)
    print("📊 TRIANGLE DETECTOR STATISTICS")
    print("=" * 60)

    data_manager = DataManager()

    while True:
        print("\nOptions:")
        print("1. Show current dataset statistics")
        print("2. Show training history")
        print("3. Visualize triangle types")
        print("4. Exit")

        choice = input("\nSelect option (1-4): ").strip()

        if choice == '1':
            stats = data_manager.get_stats()
            Visualizer.print_stats(stats)

        elif choice == '2':
            if os.path.exists("models/training_history.json"):
                Visualizer.plot_training_history("models/training_history.json")
            else:
                print("No training history found")

        elif choice == '3':
            stats = data_manager.get_stats()
            if stats['triangle_properties']:
                types = {}
                for t in stats['triangle_properties']:
                    if isinstance(t, dict) and 'type' in t:
                        types[t['type']] = types.get(t['type'], 0) + 1

                print("\n🔺 Triangle Type Distribution:")
                for t, count in sorted(types.items(), key=lambda x: x[1], reverse=True):
                    print(f"   {t}: {count} ({count / len(stats['triangle_properties']) * 100:.1f}%)")
            else:
                print("No triangle properties available")

        elif choice == '4':
            break


if __name__ == "__main__":
    main()