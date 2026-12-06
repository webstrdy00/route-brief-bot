"""Reply to one verified, authorized WhatsApp text request. No proactive sends."""
import asyncio

from brief_demo import demo
from live_trip import resolve_live_trip
from offline_trip import parse_trip
from whatsapp_transport import WhatsAppTransport, valid_wamid


async def handle_text(config, inbound_id, text, *, live_route, verify_cctv, inspect_screen=False):
    if not valid_wamid(inbound_id) or ((verify_cctv or inspect_screen) and not live_route):
        raise ValueError('잘못된 메시지 또는 조회 모드입니다.')
    recipient = config['allowed_recipient']
    transport = WhatsAppTransport(access_token=config['access_token'], phone_number_id=config['phone_number_id'],
                                  graph_version=config['graph_version'], authorized_recipient=recipient)

    async def reply(body, initial_id):
        return await transport.send_text(recipient, body, reply_to=inbound_id if initial_id is None else initial_id)

    try:
        trip = await asyncio.to_thread(resolve_live_trip, text) if live_route else parse_trip(text)
    except ValueError:
        # Resolver errors may contain local address/coordinate choices. Never
        # echo the incoming text, exception, or private lookup results in chat.
        guidance = ('지역을 포함한 공개 장소 이름 두 개를 입력해 주세요.' if live_route else
                    '합성 예시는 수원역 → 판교역 또는 서울시청 → 여의도공원입니다.')
        await reply('경로를 확정하지 못했어요. ' + guidance, None)
        return
    await demo(trip, live_route=live_route, verify_cctv=verify_cctv, inspect_screen=inspect_screen, reply=reply)
