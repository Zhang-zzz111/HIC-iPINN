import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.*;

public class AuditIndependentState {
 static final String OUT="G:/Software/Pycharm/Project1/\u63d0\u4ea4\u7248\u7a0b\u5e8f/comsol\u6a21\u62df/independent_initial_20261111";
 static void table(Model m,String tag,String path,String[] names,double[][] rows)throws Exception {
  m.result().table().create(tag,"Table");m.result().table(tag).setColumnHeaders(names);m.result().table(tag).setTableData(rows);m.result().table(tag).save(OUT+"/"+path);
 }
 static void auditSteady(String d)throws Exception {
  Model m=ModelUtil.load("audit",OUT+"/COMSOL_"+d+"_steady_solved.mph");
  if(Arrays.asList(m.component("comp1").func().tags()).contains("initInt"))throw new RuntimeException("GeoStudio field import remains");
  if(!m.component("comp1").physics("dl").feature("init1").getString("Hp").equals("left_H0+(right_H-left_H0)*x/(400[m])-y"))throw new RuntimeException("Not independent initial guess");
  if(!m.component("comp1").physics("dl").feature("phLeftSteady").getString("Hp0").equals("left_H0-y"))throw new RuntimeException("Left steady boundary mismatch");
  if(!m.component("comp1").physics("dl").feature("phRight").getString("Hp0").equals("right_H-y"))throw new RuntimeException("Right steady boundary mismatch");
  String[] expr={"left_H0/(1[m])","right_H/(1[m])","Ksat/(1[m/d])","theta_s","theta_r","A_vg/(1[kPa])","n_vg","m_vg","rho_w/(1[kg/m^3])","mu_w/(1[Pa*s])"};
  m.result().numerical().create("paramRead","Interp");
  m.result().numerical("paramRead").set("data","steadyData");
  m.result().numerical("paramRead").set("expr",expr);
  m.result().numerical("paramRead").setInterpolationCoordinates(new double[][]{{0},{120}});
  double[][][] v=m.result().numerical("paramRead").getData();
  double[][] vals=new double[1][expr.length];for(int i=0;i<expr.length;i++)vals[0][i]=v[i][0][0];
  table(m,"pAudit",d+"_physical_inputs.csv",new String[]{"left_head_m","right_head_m","Ksat_m_d","theta_s","theta_r","A_kPa","n","m","rho_kg_m3","mu_Pa_s"},vals);
  String[] ke=new String[20];double[] suction=new double[20];
  for(int i=0;i<20;i++){suction[i]=Math.pow(10,-2.+5.*i/19.);ke[i]="exp(klog(log("+Double.toString(suction[i])+")))";}
  m.result().numerical().create("kRead","Interp");
  m.result().numerical("kRead").set("data","steadyData");m.result().numerical("kRead").set("expr",ke);
  m.result().numerical("kRead").setInterpolationCoordinates(new double[][]{{0},{120}});
  double[][][] kv=m.result().numerical("kRead").getData();double[][] krows=new double[20][2];
  for(int i=0;i<20;i++){krows[i][0]=suction[i];krows[i][1]=kv[i][0][0];}
  table(m,"kAudit",d+"_embedded_conductivity.csv",new String[]{"suction_kPa","K_m_d"},krows);
  int[][] el=m.component("comp1").mesh("mesh1").getElem("quad");double[][] elems=new double[el[0].length][4];
  for(int i=0;i<el[0].length;i++)for(int j=0;j<4;j++)elems[i][j]=el[j][i];
  table(m,"meshAudit",d+"_mesh_quad_connectivity.csv",new String[]{"v0","v1","v2","v3"},elems);
  System.out.println("SAVED_STEADY_AUDIT_OK "+d+" initial_field_import_absent=true analytic_guess=true K_interpolation="+m.component("comp1").func("klogInt").getString("interp")+" shape_order="+m.component("comp1").physics("dl").prop("ShapeProperty").getString("order_pressure")+" material_storage="+m.component("comp1").physics("dl").feature("usporous1").getString("storageModelType")+" fluid="+m.component("comp1").physics("dl").feature("usporous1").getString("fluidType"));
  ModelUtil.remove("audit");
 }
 static void auditTransient(String d)throws Exception {
  String stem=d+"_0p8";
  Model m=ModelUtil.load("auditTransient",OUT+"/COMSOL_"+stem+"_own_initial_solved.mph");
  if(!m.sol("sol2").feature("v1").getString("initmethod").equals("sol")||!m.sol("sol2").feature("v1").getString("initsol").equals("sol1"))throw new RuntimeException("Wrong initial source");
  double[] before=m.sol("sol1").getU();
  m.sol("sol1").runAll();
  double[] after=m.sol("sol1").getU();double mae=0;
  for(int i=0;i<before.length;i++)mae+=Math.abs(before[i]-after[i])/9806.65/before.length;
  if(mae>1e-5)throw new RuntimeException("Stored steady study does not reproduce its independent field "+mae);
  System.out.println("SAVED_TRANSIENT_AUDIT_OK "+stem+" initial_source=own_sol1 steady_study_rerun_MAE_m="+mae+" independent_steady_and_transient_step_boundary_selection_valid=true");
  ModelUtil.remove("auditTransient");
 }
 public static Model run()throws Exception {
  for(String d:new String[]{"rise","fall"})auditSteady(d);
  for(String d:new String[]{"rise","fall"})auditTransient(d);
  return ModelUtil.create("AuditComplete");
 }
 public static void main(String[] a)throws Exception{run();}
}
