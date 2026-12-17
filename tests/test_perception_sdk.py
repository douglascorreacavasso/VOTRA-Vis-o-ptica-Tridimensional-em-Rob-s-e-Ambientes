import base64,io,threading,unittest
from urllib.error import HTTPError
from PIL import Image
from votra.perception_sdk import VERSION,invoke,make_server,call
TOKEN="local-test-token_"+"x"*32
def image_data():
    b=io.BytesIO();Image.new("RGB",(64,64),(100,100,100)).save(b,format="PNG")
    return base64.b64encode(b.getvalue()).decode()
class SDKTest(unittest.TestCase):
    def test_embedded_and_http(self):
        op="articulation.measure";payload={"points":[[1,0],[0,0],[0,1]],"joints":{"hinge":[0,1,2]}};expected="votra.articulation-measure.v1"
        expected_result=invoke({"protocol":VERSION,"operation":op,"payload":payload})
        self.assertEqual(expected_result["result"]["schema"],expected)
        with make_server(TOKEN) as server:
            t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            try:
                port=server.server_port
                self.assertEqual(call(port,TOKEN,op,payload),expected_result)
                self.assertIn(op,call(port,TOKEN,"capabilities",{})["result"]["operations"])
                with self.assertRaises(HTTPError) as error:call(port,"z"*40,op,payload)
                self.assertEqual(error.exception.code,401)
                with self.assertRaises(HTTPError) as error:call(port,TOKEN,"arbitrary.execute",{})
                self.assertEqual(error.exception.code,400)
            finally:server.shutdown();t.join(5)
    def test_limits(self):
        with self.assertRaises(ValueError):make_server("short")
        with self.assertRaises(ValueError):invoke({"protocol":"bad","operation":"capabilities","payload":{}})
        with self.assertRaises(ValueError):invoke({"protocol":VERSION,"operation":"capabilities","payload":{"x":"a"*(4*1024*1024)}})
