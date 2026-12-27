package org.optioignon.phone;
/** The address rules, checked on a plain JVM: prints "wrong: 0" and ends 0 when every one holds. */
public class AddressCheck { static int bad=0; static void is(Object a,Object b,String w){ if(!java.util.Objects.equals(a,b)){bad++;System.out.println("WRONG "+w+" -> "+a);} }
 public static void main(String[] x){
  String[][] t={{"localhost:8000","http://localhost:8000"},{" LocalHost:8000/ ","http://localhost:8000"},{"127.0.0.1:8000","http://127.0.0.1:8000"},{"my-pc.example.ts.net","https://my-pc.example.ts.net"},{"https://pc.example:443/","https://pc.example"},{"https://pc.example:8443","https://pc.example:8443"},{"http://pc.example:8000",null},{"http://192.168.1.4:8000",null},{"https://a@pc.example",null},{"https://pc.example/x",null},{"https://pc.example?q",null},{"javascript://x",null},{"file:///etc",null},{"",null},{null,null},{"pc example",null},{"localhost.evil.com:8000","https://localhost.evil.com:8000"},{"http://localhost.evil.com",null},{"http://localhost:8000@evil.com",null},{"https://pc:99999",null}};
  for(String[] r:t) is(Address.of(r[0]),r[1],"of "+r[0]);
  String o="http://localhost:8000";
  is(Address.owns(o,o+"/chat/1?a=b#c"),true,"own"); is(Address.owns(o,o),true,"bare"); is(Address.owns(o,"http://localhost:8001/"),false,"port"); is(Address.owns(o,"http://localhost:8000.evil.com/"),false,"suffix"); is(Address.owns(o,"http://localhost:8000@evil.com/"),false,"user"); is(Address.owns(o,o+"/a|b"),true,"odd path"); is(Address.owns(o,"http://localhost:8000@evil.com/a|b"),false,"odd user"); is(Address.owns(o,"about:blank"),false,"blank"); is(Address.owns(o,o+"/\\evil"),false,"slash");
  is(Address.owns(o,"blob:"+o+"/x"),false,"blob");
  System.out.println("wrong: " + bad); if (bad > 0) System.exit(1); } }
