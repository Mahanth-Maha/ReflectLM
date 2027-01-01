#!/usr/bin/env python
import argparse
import json
from stage01_ToolCallingAgent__CPT.Phase_02_Agent_05_ThinkingAgent import ThinkingAgent

RESET='\033[0m'; USER='\033[96m'; BOT='\033[92m'; TOOL='\033[93m'; DIM='\033[2m'; TOOLRESP='\033[94m'


def banner(model):
    print('='*60)
    print(f'ReflectLM Thinking Chat — model: {model}')
    print('Type your message, or /reset, /history, /trace, /exit')
    print('='*60 + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--model_name', default='qwen2.5-1.5b-finetuned-ep-002')
    ap.add_argument('--max_iterations', type=int, default=12)
    ap.add_argument('--show_think', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--max_history_turns', type=int, default=12)
    args = ap.parse_args()
    # if args.verbose:
    #     args.show_think = True
    agent = ThinkingAgent(base_url=f'http://localhost:{args.port}/v1', model_name=args.model_name, max_iterations=args.max_iterations)
    history = []
    last_trace = None
    banner(args.model_name)

    while True:
        try:
            print(f'{USER}You: {RESET}',end='')
            user_in = input().strip()
        except (EOFError, KeyboardInterrupt):
            print('\nExiting.')
            break

        if not user_in:
            continue
        if user_in == '/exit':
            break
        if user_in == '/reset':
            history = []
            last_trace = None
            print('(conversation history cleared)\n')
            continue
        if user_in == '/history':
            print(json.dumps(history, indent=2, ensure_ascii=False))
            continue
        if user_in == '/trace':
            if last_trace is None:
                print('(no trace yet)')
            else:
                print(json.dumps({
                    'think_blocks': last_trace.think_blocks,
                    'tool_calls_made': last_trace.tool_calls_made,
                    'tool_results': last_trace.tool_results,
                    'final_answer': last_trace.final_answer,
                    'error': last_trace.error,
                }, indent=2, ensure_ascii=False))
            continue

        trimmed = history[-(args.max_history_turns*2):]
        trace = agent.run(user_in, history=trimmed,verbose=args.verbose)
        last_trace = trace
            
        if args.show_think and trace.think_blocks:
            for i, t in enumerate(trace.think_blocks, 1):
                print(f'{DIM}[think {i}] {t}{RESET}')
        if not args.verbose:
            for it,item in enumerate(trace.tool_calls_made):
                # if args.verbose:
                #     print(f'{TOOLRESP}[Think]{trace.think_blocks[it]}{RESET}')
                print(f'{TOOL}[tool] {item["name"]}({json.dumps(item["arguments"], ensure_ascii=False)}){RESET}')
                # if args.verbose:
                #     print(f'{TOOLRESP}[tool response]{trace.tool_results[it]}{RESET}')
        
        if not args.verbose:
            print(f'{BOT}Bot: {RESET} {trace.final_answer}\n')

        history.append({'role': 'user', 'content': user_in})
        history.append({'role': 'assistant', 'content': trace.final_answer})

if __name__ == '__main__':
    main()
    


""" QUESTIONS

write a poem on Moon

if A is mother and B is Son, B has a daughter C, D is brother of C and E is father of D, then what is the relation ship between A and E?

find temperature of chennai

who is alan turing?

what is temperature of Narayanavanam and Guntur? which has cool temperture?

what is Lepakshi famous for? and what is temperature now there?

"""