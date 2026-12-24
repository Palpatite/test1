"""Submit saved EDA Runtime MCP requests; run with the installed ADS Bridge venv."""
import argparse
import json
from pathlib import Path


def response_exit_code(response):
    result=response.get('result',{})
    state=result.get('structuredContent',{}).get('run',{}).get('state')
    if response.get('error') or result.get('isError') or state in ('failed','cancelled','timed_out'):
        return 1
    return 2 if state is not None and state!='passed' else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True)
    args=parser.parse_args()
    from eda_bridge_runtime.mcp_server import MCPRuntimeServer
    server=MCPRuntimeServer()
    try:
        server.handle(dict(jsonrpc='2.0',id=1,method='initialize',params=dict(
            protocolVersion='2025-11-25',capabilities={},clientInfo=dict(name='test1-layout',version='1'))))
        request=json.loads(args.request.read_text(encoding='utf-8'))
        response=server.handle(dict(jsonrpc='2.0',id=2,method='tools/call',params=request))
        args.result.parent.mkdir(parents=True,exist_ok=True)
        args.result.write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(response,ensure_ascii=True),flush=True)
        return response_exit_code(response)
    finally:
        server.close()


if __name__=='__main__':
    raise SystemExit(main())
