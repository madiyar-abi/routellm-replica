import sys
from router import RouteLLM

def main():
    print("\n" + "=" * 65)
    print("🧠 ROUTELLM REPLICA: INTERACTIVE SEMANTIC GATEWAY DEMO")
    print("Built by Rat Madiyar (TKS Focus Stage 2: Build)")
    print("=" * 65)

    router = RouteLLM(threshold=0.55)

    print("\nRouter initialized with threshold tau = 0.55.")
    print("Type any prompt to see the real-time routing decision, or 'exit' to quit.\n")

    while True:
        try:
            prompt = input("\n👉 Enter prompt: ").strip()
            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit"):
                print("Exiting demo. Keep optimizing!")
                break

            decision = router.route(prompt)

            print("\n--- Routing Decision ---")
            print(f"Selected Model : \033[1m{decision.selected_model.upper()}\033[0m ({decision.selected_tier.capitalize()} Tier)")
            print(f"Win Probability: {decision.win_probability:.4f} (Threshold: {decision.threshold})")
            print(f"Router Latency : {decision.router_latency_ms:.2f} ms")
            print(f"Estimated Cost : ${decision.estimated_cost_usd:.6f} (Savings: {decision.savings_percent:.1f}%)")
            
            if decision.win_probability >= decision.threshold:
                print("Analysis       : \033[92mHigh complexity detected -> Escalated to frontier model.\033[0m")
            else:
                print("Analysis       : \033[94mStandard difficulty detected -> Dispatched to lightweight model.\033[0m")

        except KeyboardInterrupt:
            print("\nExiting demo.")
            break

if __name__ == "__main__":
    main()
